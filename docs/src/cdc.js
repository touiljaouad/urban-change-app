const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, ShadingType,
  AlignmentType, HeadingLevel, LevelFormat, BorderStyle, PageBreak, Footer, ImageRun, PageNumber,
  TableOfContents,
} = require("docx");

const FONT = "Arial";
const W = 9638; // A4 content width (11906 - 2 x 1134)
const BLUE = "1F4E79";

const p = (text, opts = {}) => new Paragraph({
  spacing: { after: 120 }, ...opts,
  children: Array.isArray(text) ? text : [new TextRun({ text, font: FONT, size: 22 })],
});
const r = (text, o = {}) => new TextRun({ text, font: FONT, size: 22, ...o });
const b = (text) => r(text, { bold: true });
const code = (text) => new TextRun({ text, font: "Consolas", size: 20 });
const h1 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(text)] });
const h2 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(text)] });
const bullet = (children) => new Paragraph({ numbering: { reference: "bul", level: 0 }, spacing: { after: 60 },
  children: typeof children === "string" ? [r(children)] : children });
let numRef = 0;
const numbered = (items) => { const ref = `num${numRef++}`; numberingConfigs.push({
  reference: ref, levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 540, hanging: 360 } } } }] });
  return items.map((it) => new Paragraph({ numbering: { reference: ref, level: 0 }, spacing: { after: 80 },
    children: typeof it === "string" ? [r(it)] : it })); };
const formula = (text) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 80, after: 120 },
  children: [new TextRun({ text, font: "Cambria Math", size: 22, italics: true })] });

const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(headers, rows, widths) {
  const total = widths.reduce((a, c) => a + c, 0);
  const cell = (content, w, head, fill) => new TableCell({
    width: { size: w, type: WidthType.DXA }, borders,
    shading: head ? { type: ShadingType.CLEAR, fill: BLUE, color: "auto" } : fill ? { type: ShadingType.CLEAR, fill, color: "auto" } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({ children: typeof content === "string"
      ? [new TextRun({ text: content, font: FONT, size: 19, bold: head, color: head ? "FFFFFF" : undefined })]
      : content })],
  });
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [
      new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, widths[i], true)) }),
      ...rows.map((row) => new TableRow({ children: row.map((c, i) => {
        const fill = typeof c === "object" && c && c.fill ? c.fill : null;
        return cell(fill ? c.text : c, widths[i], false, fill);
      }) })),
    ],
  });
}
const space = () => new Paragraph({ spacing: { after: 60 }, children: [] });
const DONE = { fill: "E2EFDA" }, NOW = { fill: "FFF2CC" }, TODO = { fill: "F2F2F2" };
const st = (s, kind) => ({ text: s, fill: kind.fill });

const numberingConfigs = [
  { reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 540, hanging: 360 } } } }] },
];

// ------------------------------------------------------------------ content
const body = [];

// Cover page (page de garde, same layout as the FSBM reports)
const TNR = "Times New Roman";
const t = (text, o = {}) => new TextRun({ text, font: TNR, size: 24, ...o });
const cp = (children, o = {}) => new Paragraph({ alignment: AlignmentType.CENTER, ...o, children });
const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const noBorders = { top: none, bottom: none, left: none, right: none, insideHorizontal: none, insideVertical: none };
const bare = (w, children, align = AlignmentType.CENTER) => new TableCell({ width: { size: w, type: WidthType.DXA },
  borders: noBorders, verticalAlign: "center", children: children.map((c) => (c instanceof Paragraph ? c : new Paragraph({ alignment: align, children: [c] }))) });
const img = (file, w, h) => new ImageRun({ type: "png", data: fs.readFileSync(file), transformation: { width: w, height: h } });
const PH = { highlight: "yellow" }; // placeholders still to fill in
body.push(
  new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: [2000, 5638, 2000], borders: noBorders,
    rows: [new TableRow({ children: [
      bare(2000, [img("logo_maroc.png", 80, 85)]),
      bare(5638, [cp([t("Université Hassan II de Casablanca", { bold: true })]), cp([t("Faculté des Sciences Ben M’Sick", { bold: true })])]),
      bare(2000, [img("logo_fsbm.png", 115, 72)]),
    ] })] }),
  cp([t("Master Intelligence Artificielle - 1re année")], { spacing: { before: 480 } }),
  cp([t("CAHIER DES CHARGES", { bold: true, size: 36 })], { spacing: { before: 1440, after: 160 } }),
  cp([t("Module : ", { bold: true, size: 28 }), t("[Nom du module]", { bold: true, size: 28, ...PH })], { spacing: { after: 360 } }),
  cp([t("Détection du changement urbain par intelligence artificielle et Google Earth Engine")], { spacing: { after: 60 } }),
  cp([t("Application urban-change-app : images Sentinel-2, masques Dynamic World et modèle U-Net")], { spacing: { after: 60 } }),
  cp([t("Zones d’étude : Casablanca et Berrechid (2018 – 2021 – 2024)")], { spacing: { after: 1440 } }),
  new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: [4819, 4819], borders: noBorders,
    rows: [new TableRow({ children: [
      bare(4819, [cp([t("Réalisé par :", { underline: {} })]), cp([t("Yahia EZ-ZEMMOURI", { bold: true })])]),
      bare(4819, [cp([t("Encadré par :", { underline: {} })]), cp([t("[Nom de l’encadrant(e)]", { bold: true, ...PH })])]),
    ] })] }),
  cp([t("Année universitaire 2026 - 2027")], { spacing: { before: 1200 } }),
  cp([t("Version 1.2 — 21 décembre 2026", { size: 20, color: "595959" })], { spacing: { before: 120 } }),
  new Paragraph({ children: [new PageBreak()] }),
  new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("Sommaire")] }),
  new TableOfContents("Sommaire", { hyperlink: true, headingStyleRange: "1-2" }),
  new Paragraph({ children: [new PageBreak()] }),
);

// 1
body.push(h1("1. Contexte et objectifs"),
  p("Le projet mesure l'extension urbaine d'une zone entre deux années, à partir d'images satellites réelles de Google Earth Engine et d'un modèle d'IA de segmentation (U-Net)."),
  p("La croissance rapide des villes marocaines rend nécessaire un outil simple pour quantifier les nouvelles surfaces bâties. L'application actuelle fonctionne, mais son modèle a été entraîné sur des images synthétiques : ses résultats ne sont pas exploitables sur des images réelles."),
  p([b("Objectifs :")]),
  ...numbered([
    "Récupérer automatiquement des images Sentinel-2 réelles (10 m par pixel) pour une zone et deux années choisies.",
    "Entraîner le U-Net sur des données réelles (images Sentinel-2 et masques de bâti Dynamic World), sur un serveur JupyterLab avec GPU.",
    "Produire une carte de changement et des statistiques fiables en km².",
    "Conserver l'interface Streamlit existante et l'export PDF.",
    "Mesurer et comparer l'extension urbaine de Casablanca et de Berrechid entre 2018, 2021 et 2024.",
  ]),
  p([b("Zones d'étude : "), r("Casablanca, la métropole, et Berrechid, ville moyenne située à environ 35 km au sud. Les deux villes sont exclues de l'entraînement : les résultats obtenus sur elles mesurent honnêtement la qualité du modèle.")]),
  p([b("Utilisateurs visés : "), r("étudiants, enseignants et urbanistes souhaitant analyser l'évolution d'une ville sans compétence en télédétection.")]),
);

// 2
body.push(h1("2. Analyse de l'existant"),
  p("L'existant est une application Streamlit fonctionnelle dont le modèle n'a jamais vu d'image satellite réelle."),
  table(["Fichier", "Rôle", "Constat"], [
    ["app.py", "Interface : import de 2 images, prédiction, carte de changement, statistiques, PDF", "Fonctionnel, interface soignée"],
    ["model.py", "U-Net 3 canaux RGB vers 2 classes (urbain / non urbain)", "Architecture correcte, réutilisée"],
    ["best.pth (53 Mo)", "Poids entraînés, environ 13 millions de paramètres", "Entraîné sur 600 images synthétiques"],
    ["rebase/Urban_Model.ipynb", "Notebook Colab d'entraînement initial", "Données générées : formes grises sur fond vert"],
  ], [2200, 4438, 3000]),
  space(),
  p([b("Limites identifiées :")]),
  bullet([b("Données fictives : "), r("le modèle a appris « gris = urbain, vert = non urbain ». Les sols nus et secs risquent d'être classés urbains.")]),
  bullet([b("Surfaces fausses : "), r("toute image importée est redimensionnée en 256 × 256 alors que le calcul suppose 10 m par pixel.")]),
  bullet([b("Année devinée "), r("depuis les métadonnées ou le nom du fichier.")]),
  bullet([b("Nuages et saisons "), r("non gérés : des différences de luminosité peuvent passer pour des changements.")]),
  bullet([b("Taux annuel "), r("calculé comme une moyenne simple au lieu d'un taux composé.")]),
);

// 3
body.push(h1("3. Besoins fonctionnels"),
  table(["ID", "Besoin", "Priorité"], [
    ["F1", "Choisir la source : « Google Earth Engine » ou « Import d'images » (mode actuel conservé)", "Haute"],
    ["F2", "Saisir la zone : latitude et longitude, ou choix d'une ville prédéfinie (Casablanca, Berrechid)", "Haute"],
    ["F3", "Choisir l'année T1 et l'année T2 (2017 à l'année en cours)", "Haute"],
    ["F4", "Télécharger une image Sentinel-2 sans nuages par année (composite médian, mêmes mois chaque année)", "Haute"],
    ["F5", "Segmenter chaque image avec le U-Net (masque urbain / non urbain)", "Haute"],
    ["F6", "Calculer la carte de changement : stable non urbain, nouvel urbain, perte, stable urbain", "Haute"],
    ["F7", "Afficher les statistiques en km² et en % (section 6)", "Haute"],
    ["F8", "Comparer avec la carte de référence Dynamic World", "Moyenne"],
    ["F9", "Exporter un rapport PDF (images, masques, carte, statistiques, coordonnées, dates)", "Moyenne"],
    ["F10", "Analyser une zone plus grande que 2,56 km en assemblant plusieurs tuiles", "Basse"],
    ["F11", "Chaîne d'entraînement reproductible sur JupyterLab avec GPU", "Haute"],
  ], [800, 7438, 1400]),
);

// 4
body.push(h1("4. Données et sources"),
  p("Toutes les données viennent du catalogue gratuit de Google Earth Engine (usage non commercial). L'imagerie très haute résolution de Google Earth (Maxar, Airbus) n'y est pas disponible."),
  table(["Jeu de données", "Identifiant Earth Engine", "Résolution", "Usage"], [
    ["Sentinel-2 surface", "COPERNICUS/S2_SR_HARMONIZED", "10 m", "Images d'entrée (bandes B4, B3, B2 = RGB), depuis 2017"],
    ["Cloud Score+", "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED", "10 m", "Masque des nuages pixel par pixel"],
    ["Dynamic World", "GOOGLE/DYNAMICWORLD/V1", "10 m", "Masques « bâti » annuels : cible d'entraînement et contrôle"],
  ], [1900, 3500, 1100, 3138]),
  space(),
  p([b("Préparation des images :")]),
  bullet("Masque des nuages Cloud Score+ (pixels gardés si score « clair » ≥ 0,6)."),
  bullet("Composite médian de juin à septembre, les mêmes mois chaque année, pour éviter les faux changements saisonniers."),
  bullet("Conversion en 8 bits identique pour l'entraînement et l'application : réflectance 0 à 3000 ramenée à 0 – 255."),
  bullet("Grille fixe en projection UTM : 256 × 256 pixels de 10 m, soit 2,56 km × 2,56 km (6,55 km²)."),
  p([b("Masque d'entraînement : "), r("un pixel est « urbain » si la classe la plus fréquente de Dynamic World sur l'année est « built » (bâti).")]),
  p([b("Jeu de données : "), r("tuiles placées sur une grille autour du centre de chaque ville (rayon de 12 km, 6 km pour Berrechid), 3 années (2018, 2021, 2024), 7 villes, soit environ 1 300 couples image + masque. Le découpage se fait par ville : Casablanca et Berrechid ne servent qu'au test.")]),
  table(["Ville", "Rôle", "Tuiles × années"], [
    ["Marrakech, Fès, Agadir, Tanger", "Entraînement", "4 × 69 × 3 = 828"],
    ["Rabat-Salé", "Validation (choix du meilleur modèle)", "69 × 3 = 207"],
    [{ text: "Casablanca (rayon 12 km, environ 452 km²)", fill: "DEEAF6" }, { text: "Zone d'étude et test (jamais vue)", fill: "DEEAF6" }, { text: "69 × 3 = 207", fill: "DEEAF6" }],
    [{ text: "Berrechid (rayon 6 km, environ 138 km²)", fill: "DEEAF6" }, { text: "Zone d'étude et test (jamais vue)", fill: "DEEAF6" }, { text: "21 × 3 = 63", fill: "DEEAF6" }],
  ], [3600, 3638, 2400]),
  p([r("Les tuiles en mer ou sans données exploitables sont écartées automatiquement ; les effectifs réels seront un peu inférieurs.", { italics: true, size: 20 })]),
);

// 5
body.push(h1("5. Modèle d'IA et méthode de détection"),
  p("La méthode est une comparaison post-classification : chaque image est segmentée séparément par le U-Net, puis les deux masques sont comparés pixel par pixel."),
  h2("5.1 Segmentation par U-Net"),
  p("L'entrée est un tenseur 3 × 256 × 256 (RGB divisé par 255). L'encodeur enchaîne des blocs (convolution 3 × 3, normalisation par lot, ReLU) et des réductions par max-pooling jusqu'à 16 × 16 × 512. Le décodeur remonte à 256 × 256 par interpolation bilinéaire et réutilise les détails de l'encodeur grâce aux connexions de saut. Une convolution 1 × 1 donne deux scores par pixel."),
  formula("y(i, j) = Σc Σu Σv w(c, u, v) · x(c, i+u, j+v) + b"),
  formula("ŷ = γ · (y − μ) / √(σ² + ε) + β        ReLU(z) = max(0, z)"),
  h2("5.2 Probabilité et seuil"),
  formula("P(urbain) = e^z₁ / (e^z₀ + e^z₁)        M(i, j) = 1 si P(urbain) > 0,5, sinon 0"),
  h2("5.3 Carte de changement"),
  formula("CM = 2 · M₁ + M₂"),
  table(["M1 (T1)", "M2 (T2)", "Code", "Signification"], [
    ["0", "0", "0", "Non urbain stable"],
    ["0", "1", "1", "Nouvel urbain (extension)"],
    ["1", "0", "2", "Perte d'urbain"],
    ["1", "1", "3", "Urbain stable"],
  ], [1500, 1500, 1200, 5438]),
  h2("5.4 Entraînement"),
  p("Perte = 50 % entropie croisée + 50 % Dice ; optimiseur AdamW (taux 1e-4, décroissance cosinus sur 40 époques) ; écrêtage du gradient à 1,0 ; précision mixte sur GPU ; augmentations (rotations, symétries, luminosité). Le meilleur modèle est celui qui a la meilleure IoU de validation."),
  formula("L = 0,5 · [ −(1/N) Σ (y log p + (1 − y) log(1 − p)) ] + 0,5 · [ 1 − (2 Σ p·y + 1) / (Σ p + Σ y + 1) ]"),
  formula("IoU = TP / (TP + FP + FN)"),
);

// 6
body.push(h1("6. Indicateurs et statistiques"),
  p("Chaque pixel couvre 10 m × 10 m = 100 m² = 0,0001 km² ; une tuile couvre 6,5536 km²."),
  table(["Indicateur", "Formule", "Unité"], [
    ["Surface urbaine T1 / T2", "U = ΣM × 0,0001", "km²"],
    ["Taux d'urbanisation", "U / surface de la zone × 100", "%"],
    ["Nouvel urbain", "nombre de pixels (CM = 1) × 0,0001", "km²"],
    ["Perte d'urbain", "nombre de pixels (CM = 2) × 0,0001", "km²"],
    ["Urbain stable", "nombre de pixels (CM = 3) × 0,0001", "km²"],
    ["Variation nette", "U2 − U1", "km²"],
    ["Croissance totale", "(U2 − U1) / U1 × 100", "%"],
    ["Taux annuel composé", "((U2 / U1)^(1 / (T2 − T1)) − 1) × 100", "% par an"],
    ["Accord avec Dynamic World", "IoU entre masque du modèle et masque Dynamic World", "0 à 1"],
  ], [2900, 5038, 1700]),
  h2("Résultats attendus par zone d'étude"),
  p("Pour chaque ville, les indicateurs sont calculés sur toutes ses tuiles, pour chaque période :"),
  table(["Zone", "Surface analysée", "Périodes comparées", "Livrables"], [
    ["Casablanca", "69 tuiles, environ 452 km²", "2018 → 2021, 2021 → 2024, 2018 → 2024", "Cartes de changement, tableau des indicateurs, rapport PDF"],
    ["Berrechid", "21 tuiles, environ 138 km²", "2018 → 2021, 2021 → 2024, 2018 → 2024", "Cartes de changement, tableau des indicateurs, rapport PDF"],
    ["Comparaison", "—", "2018 → 2024", "Taux annuel composé des deux villes côte à côte"],
  ], [1700, 2400, 2800, 2738]),
);

// 7
body.push(h1("7. Architecture et configuration du projet"),
  p("Le système a deux parties : un entraînement réalisé une fois sur JupyterLab avec GPU, et l'application Streamlit qui réutilise le modèle entraîné à chaque analyse."),
  h2("7.1 Fichiers du projet"),
  table(["Fichier", "Rôle", "État"], [
    ["config.py", "Configuration unique : projet Earth Engine, réglages d'image, villes, hyperparamètres", st("Fait", DONE)],
    ["gee_fetch.py", "Téléchargement d'une tuile Sentinel-2 RGB + masque Dynamic World pour un point et une année", st("Fait, à tester", NOW)],
    ["gee_dataset.py", "Création du jeu de données (tuiles .npz + manifeste CSV), reprise possible", st("Fait, à tester", NOW)],
    ["train.py", "Entraînement GPU, sauvegarde du meilleur modèle, évaluation sur Casablanca et Berrechid", st("Fait, à tester", NOW)],
    ["train_gee.ipynb", "Notebook JupyterLab qui enchaîne toutes les étapes", st("Fait, à tester", NOW)],
    ["model.py", "Architecture U-Net", st("Inchangé", DONE)],
    ["app.py", "Mode Earth Engine, statistiques corrigées, comparaison Dynamic World", st("À faire", TODO)],
  ], [2000, 5638, 2000]),
  h2("7.2 Configuration enregistrée"),
  table(["Élément", "Valeur"], [
    ["Projet Google Cloud", "exp-urbain (compte universitaire etu.univh2c.ma)"],
    ["Enregistrement Earth Engine", "Usage non commercial, niveau « Communauté », valable jusqu'au 21 juin 2028, sans carte bancaire"],
    ["Dépôt Git", "github.com/touiljaouad/urban-change-app, branche yahia uniquement"],
    ["Accès Git", "Clé SSH locale dans .keys/ (exclue du dépôt)"],
    ["Environnement Python", "Dossier .venv/ local (exclu du dépôt), dépendances dans requirements.txt"],
    ["Fichiers exclus du dépôt", ".keys/, .venv/, data/, models/, gee_samples/, vidéo du projet"],
    ["Modèle utilisé par l'app", "best.pth (remplacé par models/best.pth après validation)"],
  ], [3000, 6638]),
);

// 8
body.push(h1("8. Procédure d'entraînement sur JupyterLab (GPU)"),
  p("Toutes les étapes sont regroupées dans le notebook train_gee.ipynb ; elles peuvent aussi être lancées dans un terminal."),
  ...numbered([
    [b("Récupérer le projet : "), code("git clone git@github.com:touiljaouad/urban-change-app.git"), r(" puis "), code("git checkout yahia"), r(" (ou git pull).")],
    [b("Installer les dépendances : "), code("pip install -r requirements.txt"), r(". Vérifier que le GPU est visible (torch.cuda.is_available()).")],
    [b("Se connecter à Earth Engine : "), code("earthengine authenticate --auth_mode=notebook"), r(", avec le compte etu.univh2c.ma. Le projet exp-urbain est lu dans config.py.")],
    [b("Tester une tuile : "), code("python gee_fetch.py --lat 33.5564 --lon -7.4856 --year 2024"), r(" (image et masque enregistrés dans gee_samples/).")],
    [b("Essai du jeu de données : "), code("python gee_dataset.py --limit 5"), r(" (5 tuiles par ville).")],
    [b("Jeu complet : "), code("python gee_dataset.py"), r(" (environ 1 300 tuiles-années ; relancer reprend là où il s'est arrêté).")],
    [b("Contrôle visuel : "), r("afficher quelques images et masques dans le notebook ; vérifier l'alignement et la part de bâti.")],
    [b("Essai d'entraînement : "), code("python train.py --epochs 3"), r(" pour vérifier la chaîne.")],
    [b("Entraînement complet : "), code("python train.py"), r(" (40 époques ; le meilleur modèle est enregistré dans models/best.pth).")],
    [b("Évaluation : "), code("python train.py --test-only"), r(" : IoU, précision, rappel, F1 et écart de surface, pour Casablanca et Berrechid ensemble puis séparément.")],
    [b("Publication : "), r("si l'IoU de test est d'au moins 0,60, copier models/best.pth vers best.pth, puis commit et push sur la branche yahia.")],
  ]),
);

// 9
body.push(h1("9. Exigences non fonctionnelles"),
  table(["Domaine", "Exigence"], [
    ["Performance", "Analyse d'une tuile (2 téléchargements + 2 prédictions) en moins de 60 s sur CPU"],
    ["Coût", "0 € : Earth Engine non commercial ; GPU de l'environnement JupyterLab"],
    ["Sécurité", "Aucune clé, aucun jeton ni identifiant dans le dépôt ni dans les échanges écrits"],
    ["Reproductibilité", "Graine aléatoire fixée ; réglages centralisés dans config.py ; manifeste des tuiles enregistré"],
    ["Portabilité", "Python 3.10+, exécution locale (Linux / WSL), JupyterLab GPU, Streamlit Cloud"],
    ["Maintenabilité", "Code Earth Engine isolé de l'interface ; mêmes réglages d'image pour entraînement et application"],
    ["Gestion de version", "Travail sur la branche yahia uniquement ; données et modèles intermédiaires hors dépôt"],
  ], [2600, 7038]),
);

// 10
body.push(h1("10. Planning : étapes réalisées et à venir"),
  p("Les dates des étapes terminées sont réelles ; les dates des étapes à venir sont prévisionnelles et à confirmer par l'équipe."),
  table(["#", "Étape", "Livrable", "Date", "Statut"], [
    ["0", "Analyse de l'existant", "Analyse du code, explication mathématique, découverte des données synthétiques", "19/12/2026", st("Réalisé", DONE)],
    ["1", "Accès Git", "Clé SSH, .gitignore, notebook déplacé sur la branche yahia", "19/12/2026", st("Réalisé", DONE)],
    ["2", "Cahier des charges", "Version 1 (Claude Docs), puis cette version Word", "21/12/2026", st("Réalisé", DONE)],
    ["3", "Accès Earth Engine", "Projet exp-urbain créé et enregistré en usage non commercial", "21/12/2026", st("Réalisé", DONE)],
    ["4", "Code de la chaîne de données et d'entraînement", "config.py, gee_fetch.py, gee_dataset.py, train.py, train_gee.ipynb", "21/12/2026", st("Réalisé (non testé)", DONE)],
    ["5", "Environnement et authentification", "API activée sur exp-urbain, .venv, earthengine authenticate, test d'une tuile", "22/12/2026", st("En cours", NOW)],
    ["6", "Jeu de données", "Environ 1 300 tuiles-années + manifeste, contrôle visuel", "23 – 24/12/2026", st("À faire", TODO)],
    ["7", "Entraînement GPU", "models/best.pth, courbes, IoU de test ≥ 0,60", "28 – 31/12/2026", st("À faire", TODO)],
    ["8", "Intégration dans l'application", "Mode Earth Engine, statistiques corrigées, comparaison Dynamic World, PDF", "04 – 08/01/2027", st("À faire", TODO)],
    ["9", "Tests et démonstration", "Analyse de Casablanca et Berrechid (2018 → 2024), rapports PDF, présentation", "11 – 15/01/2027", st("À faire", TODO)],
  ], [450, 2200, 3888, 1500, 1600]),
);

// 11
body.push(h1("11. Risques et limites"),
  table(["Risque ou limite", "Effet", "Mesure"], [
    ["Résolution de 10 m", "Petites constructions (< 100 m²) invisibles", "Annoncer la résolution ; analyse à l'échelle du quartier"],
    ["Sentinel-2 depuis 2017 seulement", "Pas d'analyse avant 2017", "Option ultérieure : Landsat 30 m"],
    ["Masques Dynamic World imparfaits", "Le modèle apprend aussi leurs erreurs", "Contrôle visuel d'un échantillon"],
    ["Sols nus confondus avec le bâti", "Faux « nouvel urbain » en zone aride", "Exemples variés à l'entraînement ; seuil ajustable"],
    ["Nuages, saisons, éclairage", "Faux changements", "Composite médian, mêmes mois chaque année"],
    ["Quotas Earth Engine (niveau Communauté)", "Téléchargements lents ou refusés", "8 requêtes en parallèle, reprise automatique"],
    ["Accès GPU limité", "Entraînement interrompu", "Meilleur modèle sauvegardé à chaque amélioration"],
    ["Fuite de secrets", "Accès non autorisé aux comptes", ".gitignore ; aucun jeton dans le code ni les messages"],
  ], [2900, 3100, 3638]),
);

// 12
body.push(h1("12. Critères d'acceptation"),
  bullet("Pour un point et deux années saisis, l'application affiche les deux images, les deux masques, la carte de changement et les statistiques en moins de 60 s."),
  bullet("Le modèle réentraîné atteint une IoU d'au moins 0,60 sur Casablanca et sur Berrechid (villes jamais vues). Seuil à confirmer après le premier entraînement."),
  bullet("Pour Casablanca et Berrechid, la surface urbaine du modèle s'écarte de moins de 15 % de celle de Dynamic World, pour chaque année."),
  bullet("Les surfaces sont calculées sur une grille de 10 m réelle, sans redimensionnement en mode Earth Engine."),
  bullet("Le rapport PDF contient coordonnées, années, source des images et toutes les statistiques de la section 6."),
  bullet("Le notebook train_gee.ipynb s'exécute de bout en bout sur JupyterLab GPU."),
  bullet("Aucun secret ni fichier lourd n'est présent dans le dépôt ; tout le travail est sur la branche yahia."),
);

// ------------------------------------------------------------------ document
const doc = new Document({
  creator: "Yahia Ez-Zemmouri",
  title: "Cahier des charges — Détection du changement urbain",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 30, bold: true, color: BLUE },
        paragraph: { spacing: { before: 360, after: 160 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true, color: "2E75B6" },
        paragraph: { spacing: { before: 240, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: numberingConfigs },
  sections: [{
    properties: { titlePage: true, page: { size: { width: 11906, height: 16838 },
      margin: { top: 1134, bottom: 1134, left: 1134, right: 1134 } } },
    footers: { first: new Footer({ children: [] }), default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [
      new TextRun({ text: "Cahier des charges — urban-change-app — page ", font: FONT, size: 16, color: "808080" }),
      new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 16, color: "808080" }),
    ] })] }) },
    children: body,
  }],
});

Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(process.argv[2], buf); console.log("written", process.argv[2]); });
