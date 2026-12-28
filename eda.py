"""Exploratory data analysis of an Earth Engine dataset (used by eda_berrechid.ipynb).

Each function answers one question, saves its figure in reports/eda_<dataset>/ and
returns numbers that drive a decision for training or for the app.
"""
import json
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import config
import features
import urban_stats
from gee_dataset import load_tile

B = config.DW_BUILT_CLASS
CLASS_COLOURS = ["#419bdf", "#397d49", "#88b053", "#7a87c6", "#e49635",
                 "#dfc35a", "#c4281b", "#a59b8f", "#b39fe1"]          # Dynamic World palette


class EDA:
    def __init__(self, dataset="berrechid"):
        self.dataset = dataset
        self.manifest = os.path.join(config.DATA_ROOT, dataset, "manifest.csv")
        self.out = os.path.join("reports", f"eda_{dataset}")
        os.makedirs(self.out, exist_ok=True)
        self.df = pd.read_csv(self.manifest).sort_values(["tile", "year"]).reset_index(drop=True)
        self.years = sorted(self.df.year.unique())
        self.results = {}
        self._data = None

    # ------------------------------------------------------------ helpers
    def save(self, fig, name):
        path = os.path.join(self.out, name)
        fig.savefig(path, dpi=130, bbox_inches="tight")
        return path

    @property
    def data(self):
        """All tiles in memory (about 600 MB for Berrechid): arrays indexed like self.df."""
        if self._data is None:
            raws, labels, probs = [], [], []
            for p in self.df.path:
                t = load_tile(p)
                raws.append(features.raw_from_arrays(t["s2"], t["s1"]).astype(np.float16))
                labels.append(t["dw_label"])
                probs.append(t["built_prob"])
            self._data = {"raw": np.stack(raws), "label": np.stack(labels), "prob": np.stack(probs)}
        return self._data

    def static(self, region, tile):
        p = os.path.join(config.DATA_ROOT, self.dataset, "tiles", region, f"{tile}_static.npz")
        if not os.path.exists(p):
            return None
        with np.load(p) as d:
            return {k: d[k] for k in d.files}

    def series(self, tile):
        """(indices in df, years) of one tile, sorted by year."""
        sub = self.df[self.df.tile == tile]
        return sub.index.to_numpy(), sub.year.to_numpy()

    # ------------------------------------------------------------ 1. inventory
    def inventory(self):
        """Is the data complete? Images per year, empty pixels, radar availability."""
        g = self.df.groupby("year").agg(tiles=("tile", "count"), s2_images=("n_s2", "mean"),
                                        s1_images=("n_s1", "mean"), dw_images=("n_dw", "mean"),
                                        no_radar_tiles=("n_s1", lambda s: int((s == 0).sum())),
                                        no_data_pct=("no_data", lambda s: 100 * s.mean()))
        fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
        g[["s2_images", "s1_images", "dw_images"]].plot(ax=ax[0], marker="o")
        ax[0].set_title("Images par saison (moyenne par tuile)")
        ax[0].set_xlabel("année")
        g["no_data_pct"].plot(ax=ax[1], kind="bar", color="#888")
        ax[1].set_title("Pixels sans donnée Sentinel-2 (%)")
        self.save(fig, "1_inventaire.png")
        expected = len(self.df.tile.unique()) * len(self.years)
        self.results["inventory"] = {"tile_years": len(self.df), "expected": expected,
                                     "years_without_radar": [int(y) for y, n in g.no_radar_tiles.items() if n > 0]}
        return g.round(2)

    # ------------------------------------------------------------ 2. class balance and growth
    def class_balance(self):
        """How much is built? Class balance (-> loss weight) and built-up km2 per year."""
        lab = self.data["label"]
        valid = lab != 255
        built = lab == B
        df = self.df.assign(built_frac=built.mean((1, 2)))
        per_year = (df.assign(km2=built.sum((1, 2)) * urban_stats.PX_KM2)
                    .groupby("year").km2.sum())
        shares = np.stack([np.bincount(l[l != 255].ravel(), minlength=9)[:9] for l in lab])
        shares = pd.DataFrame(shares, columns=config.DW_CLASSES).assign(year=df.year).groupby("year").sum()
        shares = 100 * shares.div(shares.sum(1), axis=0)

        fig, ax = plt.subplots(1, 3, figsize=(16, 3.8))
        ax[0].hist(100 * df.built_frac, bins=30, color="#c4281b")
        ax[0].set_title("Part de bâti par tuile-année (%)")
        per_year.plot(ax=ax[1], marker="o", color="#c4281b")
        ax[1].set_title("Surface bâtie Dynamic World (km²)")
        shares.plot(ax=ax[2], kind="bar", stacked=True, color=CLASS_COLOURS, width=0.85, legend=False)
        ax[2].set_title("Occupation du sol par année (%)")
        ax[2].legend(fontsize=7, bbox_to_anchor=(1, 1))
        self.save(fig, "2_classes_croissance.png")

        train = (df.split == "train").to_numpy()
        pos = built[train][valid[train]].mean()
        self.results["balance"] = {
            "built_share_train": float(pos),
            "pos_weight": float((1 - pos) / max(pos, 1e-6)),
            "built_km2": {int(k): round(float(v), 3) for k, v in per_year.items()},
        }
        return per_year.round(3), shares.round(1)

    # ------------------------------------------------------------ 3. separability of features
    def separability(self, n_pixels=300_000, seed=0):
        """Which features separate built from non-built? Histograms, Fisher score, JM distance,
        correlations, and a quick Random Forest test of feature groups."""
        rng = np.random.default_rng(seed)
        train = np.flatnonzero(self.df.split == "train")
        raw, lab = self.data["raw"][train], self.data["label"][train]
        n, _, h, w = raw.shape
        idx = rng.integers(0, n * h * w, size=n_pixels * 2)
        ti, rest = np.divmod(idx, h * w)
        yi, xi = np.divmod(rest, w)
        r = torch.from_numpy(raw[ti, :, yi, xi].astype(np.float32))[:, :, None, None]
        f = features.compute_features(r)[:, :, 0, 0].numpy()
        y = lab[ti, yi, xi]
        ok = (y != 255) & (np.abs(r[:, :6, 0, 0].numpy()).sum(1) > 0)
        f, y = f[ok][:n_pixels], (y[ok] == B)[:n_pixels]
        names = config.FEATURES

        rows = []
        for k, name in enumerate(names):
            a, b = f[y, k], f[~y, k]
            a, b = a[~np.isnan(a)], b[~np.isnan(b)]
            if len(a) < 10 or len(b) < 10:
                continue
            m1, m0, v1, v0 = a.mean(), b.mean(), a.var() + 1e-12, b.var() + 1e-12
            fisher = (m1 - m0) ** 2 / (v1 + v0)
            bhat = 0.125 * (m1 - m0) ** 2 * 2 / (v1 + v0) + 0.5 * np.log((v1 + v0) / 2 / np.sqrt(v1 * v0))
            rows.append({"feature": name, "mean_built": m1, "mean_other": m0,
                         "fisher": fisher, "JM": 2 * (1 - np.exp(-bhat))})
        table = pd.DataFrame(rows).sort_values("JM", ascending=False).reset_index(drop=True)

        cols = 4
        fig, axes = plt.subplots(int(np.ceil(len(names) / cols)), cols, figsize=(15, 9))
        for ax, (k, name) in zip(axes.ravel(), enumerate(names)):
            v, ok_v = f[:, k], ~np.isnan(f[:, k])
            if ok_v.sum() < 10:
                ax.set_title(f"{name} (pas de donnée)")
                continue
            lo, hi = np.percentile(v[ok_v], [1, 99])
            bins = np.linspace(lo, hi, 60)
            ax.hist(v[ok_v & ~y], bins, density=True, alpha=.55, color="#e49635", label="non bâti")
            ax.hist(v[ok_v & y], bins, density=True, alpha=.55, color="#c4281b", label="bâti")
            ax.set_title(name)
        axes.ravel()[0].legend()
        for ax in axes.ravel()[len(names):]:
            ax.axis("off")
        fig.tight_layout()
        self.save(fig, "3a_histogrammes.png")

        corr = pd.DataFrame(f, columns=names).corr()
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(names)), names, rotation=90)
        ax.set_yticks(range(len(names)), names)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{corr.iloc[i, j]:.1f}", ha="center", va="center", fontsize=6)
        fig.colorbar(im)
        ax.set_title("Corrélation entre variables")
        self.save(fig, "3b_correlations.png")

        self.results["separability"] = table.round(3).to_dict("records")
        self._pixels = (f, y)
        return table.round(3), corr.round(2)

    def feature_groups(self, n_train=60_000, n_test=60_000):
        """Does each added group of features help? Random Forest F1 on val-split pixels."""
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import f1_score

        f, y = self._pixels
        rng = np.random.default_rng(1)
        val = np.flatnonzero(self.df.split == "val")
        raw, lab = self.data["raw"][val], self.data["label"][val]
        n, _, h, w = raw.shape
        idx = rng.integers(0, n * h * w, size=n_test * 2)
        ti, rest = np.divmod(idx, h * w)
        yi, xi = np.divmod(rest, w)
        r = torch.from_numpy(raw[ti, :, yi, xi].astype(np.float32))[:, :, None, None]
        fv = features.compute_features(r)[:, :, 0, 0].numpy()
        yv = lab[ti, yi, xi]
        ok = (yv != 255) & (np.abs(r[:, :6, 0, 0].numpy()).sum(1) > 0)
        fv, yv = fv[ok][:n_test], (yv[ok] == B)[:n_test]

        names = config.FEATURES
        groups = {
            "RGB": ["B2", "B3", "B4"],
            "+ NIR": ["B2", "B3", "B4", "B8"],
            "+ SWIR": ["B2", "B3", "B4", "B8", "B11", "B12"],
            "+ indices": ["B2", "B3", "B4", "B8", "B11", "B12", "NDVI", "NDBI", "MNDWI"],
        }
        if "VV" in names:
            groups["+ radar S1"] = names
        rows = []
        for gname, cols in groups.items():
            k = [names.index(c) for c in cols]
            xt, xv = np.nan_to_num(f[:n_train][:, k]), np.nan_to_num(fv[:, k])
            rf = RandomForestClassifier(n_estimators=100, max_depth=16, n_jobs=-1, random_state=0,
                                        class_weight="balanced").fit(xt, y[:n_train])
            rows.append({"features": gname, "n": len(cols), "F1_val": f1_score(yv, rf.predict(xv))})
        table = pd.DataFrame(rows)
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.bar(table.features, table.F1_val, color="#397d49")
        ax.set_ylim(max(0, table.F1_val.min() - 0.1), 1)
        ax.set_title("Random Forest pixel : F1 (validation) par groupe de variables")
        for i, v in enumerate(table.F1_val):
            ax.text(i, v + 0.005, f"{v:.3f}", ha="center")
        self.save(fig, "3c_groupes_variables.png")
        imp = pd.Series(rf.feature_importances_, index=names).sort_values(ascending=False)
        self.results["feature_groups"] = table.round(4).to_dict("records")
        self.results["rf_importance"] = imp.round(4).to_dict()
        return table.round(4), imp.round(4)

    # ------------------------------------------------------------ 4. drift between years and normalisation
    def yearly_drift(self):
        """Do images change from year to year? Median of each band per year; normalisation stats."""
        raw = self.data["raw"]
        rows = []
        for y in self.years:
            sel = np.flatnonzero(self.df.year == y)
            r = raw[sel][:, :, ::8, ::8].astype(np.float32)           # 1 pixel in 64 is enough
            r[:, :6][r[:, :6] == 0] = np.nan
            rows.append({"year": y, **{b: float(np.nanmedian(r[:, i])) for i, b in enumerate(features.RAW_BANDS)}})
        drift = pd.DataFrame(rows).set_index("year")
        fig, ax = plt.subplots(1, 2, figsize=(13, 3.5))
        drift[config.S2_BANDS].plot(ax=ax[0], marker="o")
        ax[0].set_title("Réflectance médiane par année (Sentinel-2)")
        if config.USE_S1:
            drift[config.S1_BANDS].plot(ax=ax[1], marker="o")
            ax[1].set_title("Rétrodiffusion médiane par année (Sentinel-1, dB)")
        self.save(fig, "4_derive_annuelle.png")

        train = np.flatnonzero(self.df.split == "train")
        mean, std = features.feature_stats(torch.from_numpy(raw[train][:, :, ::4, ::4].astype(np.float32)))
        stats = {"features": config.FEATURES, "mean": mean, "std": std}
        path = os.path.join(config.DATA_ROOT, self.dataset, "feature_stats.json")
        with open(path, "w") as fh:
            json.dump(stats, fh, indent=1)
        s2 = drift[config.S2_BANDS]
        self.results["drift"] = {"max_relative_change_pct": float(100 * ((s2.max() - s2.min()) / s2.mean()).max()),
                                 "stats_file": path}
        return drift.round(4), pd.DataFrame({"mean": mean, "std": std}, index=config.FEATURES).round(4)

    # ------------------------------------------------------------ 5. label quality
    def label_quality(self, check_year=2021):
        """How reliable are the labels? DW vs ESA WorldCover 2021, built probability, flicker."""
        lab, prob = self.data["label"], self.data["prob"]
        tp = fp = fn = tn = 0
        for i in np.flatnonzero(self.df.year == check_year):
            s = self.static(self.df.region[i], self.df.tile[i])
            if s is None:
                continue
            dw, wc = lab[i] == B, s["wc_built"] == 1
            tp += int((dw & wc).sum()); fp += int((dw & ~wc).sum())
            fn += int((~dw & wc).sum()); tn += int((~dw & ~wc).sum())
        agreement = {"iou": tp / max(tp + fp + fn, 1), "dw_km2": (tp + fp) * urban_stats.PX_KM2,
                     "worldcover_km2": (tp + fn) * urban_stats.PX_KM2,
                     "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1)}

        flicker, raw_km2, filt_km2 = [], np.zeros(len(self.years)), np.zeros(len(self.years))
        for tile in self.df.tile.unique():
            idx, yrs = self.series(tile)
            if len(idx) != len(self.years):
                continue                                  # tile with a missing year: skip
            s = lab[idx] == B
            flicker.append(urban_stats.flicker_rate(s))
            raw_km2 += s.sum((1, 2)) * urban_stats.PX_KM2
            filt_km2 += urban_stats.temporal_filter(s).sum((1, 2)) * urban_stats.PX_KM2

        fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
        p = prob[lab != 255].ravel()[::50]
        ax[0].hist(p, bins=50, color="#7a87c6")
        ax[0].set_yscale("log")
        ax[0].set_title("Probabilité 'built' Dynamic World (%)")
        ax[1].plot(self.years, raw_km2, "o-", label="Dynamic World brut")
        ax[1].plot(self.years, filt_km2, "s-", label="après filtre temporel")
        ax[1].set_title("Surface bâtie (km²) : effet du filtre temporel")
        ax[1].legend()
        self.save(fig, "5_qualite_labels.png")
        self.results["labels"] = {"dw_vs_worldcover_2021": {k: round(v, 4) for k, v in agreement.items()},
                                  "flicker_rate": float(np.mean(flicker)) if flicker else None}
        return agreement, float(np.mean(flicker)) if flicker else None

    # ------------------------------------------------------------ 6. where and from what does the city grow
    def _mosaic(self, arrays, tiles):
        """Place 256 x 256 tiles on a map using their r<i>c<j> names (north up)."""
        ij = [tuple(map(int, re.match(r"r([+-]\d+)c([+-]\d+)", t).groups())) for t in tiles]
        n = max(max(abs(i), abs(j)) for i, j in ij)
        px = config.TILE_PX
        a0 = arrays[0]
        out = np.zeros(((2 * n + 1) * px, (2 * n + 1) * px) + a0.shape[2:], a0.dtype)
        for a, (i, j) in zip(arrays, ij):
            r, c = (n - i) * px, (j + n) * px
            out[r:r + px, c:c + px] = a
        return out

    def growth_maps(self):
        """Year each pixel became urban, origin of new built land, train/val/test map."""
        lab = self.data["label"]
        tiles, rgb_first, rgb_last, urb_year, splits = [], [], [], [], []
        trans = np.zeros((9, 9), np.int64)
        take = {}
        for tile in self.df.tile.unique():
            idx, yrs = self.series(tile)
            if len(idx) != len(self.years):
                continue
            s = urban_stats.temporal_filter(lab[idx] == B)
            urb_year.append(urban_stats.urbanisation_year(s, yrs))
            trans += urban_stats.transition_matrix(lab[idx[0]], lab[idx[-1]])
            for k, v in urban_stats.land_take_by_class(s[0], s[-1], lab[idx[0]]).items():
                take[k] = take.get(k, 0) + v
            raw = self.data["raw"]
            for store, i in ((rgb_first, idx[0]), (rgb_last, idx[-1])):
                s2 = (raw[i, :6].astype(np.float32) * config.S2_SCALE).transpose(1, 2, 0)
                store.append(features.rgb8(s2))
            splits.append(self.df.split[idx[0]])
            tiles.append(tile)

        uy = self._mosaic(urb_year, tiles).astype(float)
        uy[uy == 0] = np.nan
        y0, y1 = self.years[0], self.years[-1]
        fig, ax = plt.subplots(1, 3, figsize=(18, 6.5))
        ax[0].imshow(self._mosaic(rgb_first, tiles)); ax[0].set_title(f"Sentinel-2 {y0}")
        ax[1].imshow(self._mosaic(rgb_last, tiles)); ax[1].set_title(f"Sentinel-2 {y1}")
        ax[2].imshow(self._mosaic(rgb_last, tiles), alpha=0.35)
        im = ax[2].imshow(uy, cmap="plasma", interpolation="nearest")
        fig.colorbar(im, ax=ax[2], fraction=0.046, label="année d'urbanisation")
        ax[2].set_title(f"Année d'urbanisation ({y0} = déjà bâti)")
        for a in ax:
            a.axis("off")
        self.save(fig, "6a_annee_urbanisation.png")

        code = {"train": 0, "val": 1, "test": 2}
        smap = self._mosaic([np.full((config.TILE_PX, config.TILE_PX), code[s] + 1, np.uint8) for s in splits], tiles)
        fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
        from matplotlib.colors import ListedColormap
        ax[0].imshow(self._mosaic(rgb_last, tiles))
        ax[0].imshow(np.ma.masked_equal(smap, 0), cmap=ListedColormap(["#2b83ba", "#fdae61", "#d7191c"]),
                     alpha=0.35, vmin=1, vmax=3)
        ax[0].set_title("Découpage spatial : bleu = train, orange = val, rouge = test")
        ax[0].axis("off")
        tk = pd.Series(take).sort_values(ascending=True)
        ax[1].barh(tk.index, tk.values, color="#e49635")
        ax[1].set_title(f"Origine des nouvelles surfaces bâties {y0}→{y1} (km²)")
        self.save(fig, "6b_split_origine.png")

        tm = pd.DataFrame(trans * urban_stats.PX_KM2, index=config.DW_CLASSES, columns=config.DW_CLASSES)
        self.results["growth"] = {"land_take_km2": {k: round(v, 3) for k, v in take.items()}}
        return tm.round(3), tk.round(3)

    # ------------------------------------------------------------ summary
    def summary(self):
        """Decisions for training, written to reports/eda_<dataset>/summary.json."""
        r = self.results
        dec = {}
        if "balance" in r:
            dec["loss_pos_weight"] = round(r["balance"]["pos_weight"], 2)
            km2 = r["balance"]["built_km2"]
            ys = sorted(km2)
            dec["growth_dw_km2"] = f"{km2[ys[0]]:.2f} -> {km2[ys[-1]]:.2f} km2 ({ys[0]}-{ys[-1]}), " \
                                   f"CAGR {100 * urban_stats.cagr(km2[ys[0]], km2[ys[-1]], ys[-1] - ys[0]):.2f} %/an"
        if "feature_groups" in r:
            best = max(r["feature_groups"], key=lambda x: x["F1_val"])
            dec["best_feature_group"] = best["features"]
        if "labels" in r and r["labels"]["flicker_rate"] is not None:
            dec["temporal_filter_needed"] = r["labels"]["flicker_rate"] > 0.05
        r["decisions"] = dec
        with open(os.path.join(self.out, "summary.json"), "w") as fh:
            json.dump(r, fh, indent=1, default=float)
        return dec
