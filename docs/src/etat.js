// Builds docs/Etat_de_l_art_urban_change.docx  (run from docs/src: node etat.js <out.docx>)
const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, ShadingType, AlignmentType,
  HeadingLevel, LevelFormat, BorderStyle, PageBreak, Footer, PageNumber, ImageRun, PageOrientation,
  TableOfContents, ExternalHyperlink,
} = require("docx");

const FONT = "Arial", TNR = "Times New Roman", BLUE = "1F4E79";
const W = 9638, WL = 14570; // portrait / landscape content widths (A4, 2 cm margins)
const r = (text, o = {}) => new TextRun({ text, font: FONT, size: 22, ...o });
const b = (text) => r(text, { bold: true });
const it = (text) => r(text, { italics: true });
const mono = (text) => new TextRun({ text, font: "Consolas", size: 19 });
const p = (c, o = {}) => new Paragraph({ spacing: { after: 120 }, ...o, children: typeof c === "string" ? [r(c)] : c });
const h1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const h2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const bullet = (c) => new Paragraph({ numbering: { reference: "bul", level: 0 }, spacing: { after: 60 }, children: typeof c === "string" ? [r(c)] : c });
const numbering = [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 360 } } } }] }];
let nref = 0;
const numbered = (items) => { const ref = `n${nref++}`; numbering.push({ reference: ref, levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 360 } } } }] });
  return items.map((x) => new Paragraph({ numbering: { reference: ref, level: 0 }, spacing: { after: 80 }, children: typeof x === "string" ? [r(x)] : x })); };

const line = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: line, bottom: line, left: line, right: line };
function table(headers, rows, widths, size = 19) {
  const cell = (c, w, head) => new TableCell({ width: { size: w, type: WidthType.DXA }, borders,
    shading: head ? { type: ShadingType.CLEAR, fill: BLUE, color: "auto" } : undefined,
    margins: { top: 50, bottom: 50, left: 80, right: 80 },
    children: (Array.isArray(c) ? c : [c]).map((s) => new Paragraph({ children: [new TextRun({ text: s, font: FONT, size, bold: head, color: head ? "FFFFFF" : undefined })] })) });
  return new Table({ width: { size: widths.reduce((a, x) => a + x, 0), type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, widths[i], true)) }),
      ...rows.map((row) => new TableRow({ cantSplit: true, children: row.map((c, i) => cell(c, widths[i], false)) }))] });
}

// ---------------------------------------------------------------- cover (same as the cahier des charges)
const t = (text, o = {}) => new TextRun({ text, font: TNR, size: 24, ...o });
const cp = (children, o = {}) => new Paragraph({ alignment: AlignmentType.CENTER, ...o, children });
const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const noB = { top: none, bottom: none, left: none, right: none, insideHorizontal: none, insideVertical: none };
const bare = (w, children) => new TableCell({ width: { size: w, type: WidthType.DXA }, borders: noB, verticalAlign: "center",
  children: children.map((c) => (c instanceof Paragraph ? c : new Paragraph({ alignment: AlignmentType.CENTER, children: [c] }))) });
const img = (f, w, h) => new ImageRun({ type: "png", data: fs.readFileSync(f), transformation: { width: w, height: h } });
const PH = { highlight: "yellow" };
const cover = [
  new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: [2000, 5638, 2000], borders: noB, rows: [new TableRow({ children: [
    bare(2000, [img("logo_maroc.png", 80, 85)]),
    bare(5638, [cp([t("Université Hassan II de Casablanca", { bold: true })]), cp([t("Faculté des Sciences Ben M’Sick", { bold: true })])]),
    bare(2000, [img("logo_fsbm.png", 115, 72)]) ] })] }),
  cp([t("Master Intelligence Artificielle - 1re année")], { spacing: { before: 480 } }),
  cp([t("ÉTAT DE L’ART", { bold: true, size: 36 })], { spacing: { before: 1440, after: 160 } }),
  cp([t("Module : ", { bold: true, size: 28 }), t("[Nom du module]", { bold: true, size: 28, ...PH })], { spacing: { after: 360 } }),
  cp([t("Détection du changement urbain par intelligence artificielle et Google Earth Engine")], { spacing: { after: 60 } }),
  cp([t("Recherche bibliographique, synthèse et tableau comparatif des travaux")], { spacing: { after: 60 } }),
  cp([t("Zones d’étude : Casablanca et Berrechid")], { spacing: { after: 1440 } }),
  new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: [4819, 4819], borders: noB, rows: [new TableRow({ children: [
    bare(4819, [cp([t("Réalisé par :", { underline: {} })]), cp([t("Yahia EZ-ZEMMOURI", { bold: true })])]),
    bare(4819, [cp([t("Encadré par :", { underline: {} })]), cp([t("[Nom de l’encadrant(e)]", { bold: true, ...PH })])]) ] })] }),
  cp([t("Année universitaire 2026 - 2027")], { spacing: { before: 1200 } }),
  cp([t("Version 1.0 — 25 décembre 2026", { size: 20, color: "595959" })], { spacing: { before: 120 } }),
  new Paragraph({ children: [new PageBreak()] }),
  new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("Sommaire")] }),
  new TableOfContents("Sommaire", { hyperlink: true, headingStyleRange: "1-2" }),
  new Paragraph({ children: [new PageBreak()] }),
];

// ---------------------------------------------------------------- 1-2. search method and Zotero
const part1 = [
  h1("1. Méthode de recherche bibliographique"),
  p("La recherche couvre quatre axes : les plateformes et données satellites, la segmentation par apprentissage profond, la détection de changement urbain, et les études sur les villes marocaines. Elle est menée sur Google Scholar et Scopus, puis centralisée dans Zotero."),
  h2("1.1 Requêtes Google Scholar"),
  p("Google Scholar accepte les guillemets (expression exacte), OR et le signe moins ; les opérateurs « intitle: » et le filtre d'années réduisent le bruit."),
  table(["#", "Axe", "Requête à copier"], [
    ["G1", "Changement urbain + IA", "\"urban change detection\" \"deep learning\" Sentinel-2"],
    ["G2", "U-Net + bâti", "\"U-Net\" \"built-up\" OR \"urban area\" segmentation Sentinel-2"],
    ["G3", "Réseaux siamois", "\"siamese network\" \"change detection\" remote sensing"],
    ["G4", "Transformers", "transformer \"change detection\" \"remote sensing\" LEVIR-CD"],
    ["G5", "Earth Engine + urbain", "\"Google Earth Engine\" \"urban expansion\" OR \"urban growth\""],
    ["G6", "Dynamic World", "\"Dynamic World\" built-up OR urban Sentinel-2"],
    ["G7", "Maroc", "\"urban expansion\" OR \"urban growth\" Casablanca OR Morocco remote sensing"],
    ["G8", "Berrechid", "Berrechid OR \"Berrechid-Settat\" land use OR \"urban growth\""],
  ], [600, 2400, 6638]),
  h2("1.2 Requêtes Scopus (recherche avancée)"),
  p("À coller dans Scopus > Advanced document search. Filtres conseillés : années 2018 – 2026, types Article et Conference paper, langue anglaise ou française."),
  table(["#", "Requête Scopus"], [
    ["S1", "TITLE-ABS-KEY ( \"change detection\" AND ( urban OR built-up OR building ) AND ( \"deep learning\" OR \"convolutional neural network\" OR U-Net ) AND ( Sentinel-2 OR \"satellite image*\" ) )"],
    ["S2", "TITLE-ABS-KEY ( ( siamese OR transformer ) AND \"change detection\" AND \"remote sensing\" )"],
    ["S3", "TITLE-ABS-KEY ( \"Google Earth Engine\" AND ( \"urban expansion\" OR \"urban growth\" OR \"land use change\" ) )"],
    ["S4", "TITLE-ABS-KEY ( ( \"urban expansion\" OR \"urban growth\" OR urbanization OR \"land use\" ) AND ( Morocco OR Casablanca OR Berrechid ) AND ( Landsat OR Sentinel OR \"remote sensing\" ) )"],
    ["S5", "TITLE-ABS-KEY ( \"Dynamic World\" OR \"WorldCover\" ) AND TITLE-ABS-KEY ( urban OR built-up )"],
  ], [600, 9038]),
  p([it("Critères de sélection : article évalué par les pairs ; données satellites ; méthode et métriques décrites ; priorité aux travaux citables pour Casablanca, le Maroc ou Sentinel-2.")], { spacing: { before: 120 } }),
  h1("2. Centralisation dans Zotero"),
  p("Zotero récupère lui-même les métadonnées exactes à partir du DOI : il n'y a rien à recopier à la main."),
  ...numbered([
    [b("Créer la collection : "), r("clic droit sur « Ma bibliothèque » > Nouvelle collection > « Projet changement urbain », avec quatre sous-collections : 1 Données et plateformes, 2 Segmentation et changement (IA), 3 Benchmarks multi-temporels, 4 Études Maroc.")],
    [b("Importer les 14 références : "), r("sélectionner la collection, cliquer sur la baguette magique « Ajouter un document par son identifiant », coller toute la liste du fichier "), mono("docs/zotero_identifiants.txt"), r(" (un DOI ou un identifiant arXiv par ligne), puis Entrée.")],
    [b("Classer : "), r("glisser chaque référence dans sa sous-collection (colonne « Axe » du tableau comparatif) et ajouter des marqueurs : Sentinel-2, Landsat, U-Net, siamois, Random Forest, Maroc.")],
    [b("Ajouter les PDF : "), r("installer le Connecteur Zotero dans le navigateur ; sur la page d'un article, un clic enregistre la référence et le PDF accessible (accès via l'université pour Scopus et les éditeurs).")],
    [b("Prendre des notes : "), r("pour chaque article, une note Zotero avec les champs du tableau : données, modèle, algorithme, métriques, résultat principal.")],
    [b("Citer dans Word : "), r("installer le module Zotero pour Word (onglet Zotero > Add/Edit Citation, puis Add/Edit Bibliography) ; style conseillé : IEEE ou APA 7.")],
  ]),
];

// ---------------------------------------------------------------- 3. state of the art
const part2 = [
  h1("3. État de l'art"),
  h2("3.1 Plateformes et données satellites"),
  p([r("Google Earth Engine [2] met à disposition, dans le nuage, les archives Landsat et Sentinel-2 et la puissance de calcul pour les traiter sans téléchargement massif. Il est devenu l'outil standard des études d'occupation du sol à grande échelle, y compris au Maroc [12], [13].")]),
  p([r("Dynamic World [3] fournit une classification de l'occupation du sol en quasi temps réel à 10 m, produite par apprentissage profond sur chaque image Sentinel-2 depuis 2015. Sa classe « built » (bâti) est une source d'étiquettes à 10 m, disponible pour toutes les années et toutes les villes, ce qui permet d'entraîner un modèle sans annotation manuelle.")]),
  h2("3.2 Segmentation et détection de changement par apprentissage profond"),
  p([r("Le U-Net [1], proposé pour l'imagerie biomédicale, associe un encodeur, un décodeur et des connexions de saut ; il produit une carte de classes pixel par pixel et sert de base à la plupart des méthodes de segmentation en télédétection.")]),
  p([r("Daudt et al. ont créé le jeu OSCD (24 paires Sentinel-2, 2015 – 2018) pour le changement urbain [4], puis adapté le U-Net à la détection de changement avec trois réseaux entièrement convolutifs : fusion précoce (FC-EF) et deux variantes siamoises (FC-Siam-conc, FC-Siam-diff) [5]. Papadomanolaki et al. ajoutent des couches LSTM convolutives au U-Net pour exploiter plus de deux dates [6].")]),
  p([r("Sur l'imagerie très haute résolution, STANet ajoute un module d'attention spatio-temporelle à un réseau siamois et introduit le jeu LEVIR-CD (637 paires Google Earth à 0,5 m) [7] ; ChangeFormer remplace l'encodeur convolutif par un encodeur transformer hiérarchique [9]. Ces méthodes atteignent un F1 proche de 90 % sur LEVIR-CD, mais dépendent d'images à 0,5 m et d'annotations manuelles coûteuses.")]),
  h2("3.3 Suivi urbain multi-temporel à moyenne résolution"),
  p([r("SpaceNet 7 [8] suit les bâtiments sur des séries mensuelles PlanetScope (environ 4 m, 2017 – 2020, 101 séquences) avec la métrique SCOT. Hafner et al. enrichissent ce jeu avec Sentinel-1 et Sentinel-2 et proposent un apprentissage semi-supervisé qui réduit le besoin d'étiquettes pour le changement urbain à 10 m [10].")]),
  h2("3.4 Études sur les villes marocaines"),
  p([r("Les travaux sur le Maroc reposent surtout sur Landsat (30 m) et sur des classifieurs classiques. Hidalgo García et al. analysent l'expansion et la densification de Rabat, Casablanca et Marrakech de 1994 à 2024 avec une fonction de densité en S inversé, et la relient à la température de surface [11]. Ouchra et al. comparent six classifieurs supervisés sur Landsat 8 à Casablanca dans Earth Engine ; la forêt aléatoire obtient la meilleure précision globale (95,42 %, kappa 0,94) [12].")]),
  p([r("Pour la région de Berrechid-Settat, Laalaoui et al. comparent forêt aléatoire, arbre de décision et SVM sur Landsat 7 et 8 (2010, 2015, 2023) ; la forêt aléatoire atteint 91,84 % de précision globale en 2023 [13]. Nakhili et al. mesurent l'expansion urbaine et la perte de terres agricoles dans un rayon de 40 km autour de Casablanca entre 2015 et 2025, avec les indices AUER et UEII [14].")]),
  h2("3.5 Synthèse et positionnement du projet"),
  p("Trois constats ressortent de cette revue :"),
  bullet([b("Résolution : "), r("les études marocaines utilisent Landsat à 30 m ; aucune des études recensées n'applique un modèle d'apprentissage profond à Sentinel-2 (10 m) sur Casablanca et Berrechid.")]),
  bullet([b("Méthodes : "), r("elles s'appuient sur des classifieurs pixel par pixel (forêt aléatoire, SVM, KNN), sans contexte spatial, alors que les réseaux de type U-Net exploitent le voisinage des pixels.")]),
  bullet([b("Étiquettes : "), r("les méthodes profondes les plus performantes [7], [9] exigent des annotations manuelles à 0,5 m ; Dynamic World [3] offre des étiquettes de bâti à 10 m gratuites et annuelles.")]),
  p([r("Le projet se place à l'intersection de ces axes : un U-Net [1] entraîné sur Sentinel-2 avec les masques de bâti Dynamic World [3], via Earth Engine [2], appliqué par comparaison post-classification à Casablanca et Berrechid, deux villes exclues de l'entraînement. Il est évalué avec l'IoU et le F1, métriques standards des travaux [5] – [10], et comparé aux surfaces urbaines rapportées par les études marocaines [11] – [14].")]),
];

// ---------------------------------------------------------------- 4. comparison table (landscape)
const rows = [
  ["[1]", "U-Net: Convolutional Networks for Biomedical Image Segmentation", "O. Ronneberger, P. Fischer, T. Brox", "2015", "ISBI 2012 (microscopie électronique), ISBI 2015 suivi de cellules", "U-Net (encodeur-décodeur, connexions de saut)", "CNN entièrement convolutif, augmentation de données, perte pondérée", "Erreur de warping ; IoU (suivi de cellules)", "Méthodes"],
  ["[2]", "Google Earth Engine: Planetary-scale geospatial analysis for everyone", "N. Gorelick, M. Hancher, M. Dixon, S. Ilyushchenko, D. Thau, R. Moore", "2017", "Catalogue Earth Engine (Landsat, Sentinel, MODIS…)", "Plateforme de calcul (pas de modèle)", "Traitement distribué dans le nuage", "Sans objet (article de plateforme)", "Données"],
  ["[3]", "Dynamic World, Near real-time global 10 m land use land cover mapping", "C. F. Brown et al.", "2022", "Sentinel-2, 10 m, depuis 2015, mondial", "Réseau de neurones profond (classification par pixel)", "Classification d'occupation du sol en 9 classes", "Accord avec annotations expertes (+7,5 % vs meilleur produit mondial)", "Données"],
  ["[4]", "Urban Change Detection for Multispectral Earth Observation Using Convolutional Neural Networks", "R. Caye Daudt, B. Le Saux, A. Boulch, Y. Gousseau", "2018", "OSCD (créé) : 24 paires Sentinel-2, 2015 – 2018", "CNN par patchs : fusion précoce et siamois", "Classification changement / non-changement", "Précision, rappel, exactitude, F1", "Benchmarks"],
  ["[5]", "Fully Convolutional Siamese Networks for Change Detection", "R. Caye Daudt, B. Le Saux, A. Boulch", "2018", "OSCD (Sentinel-2) ; Air Change (aérien RGB)", "FC-EF, FC-Siam-conc, FC-Siam-diff (base U-Net)", "Segmentation du changement de bout en bout", "F1 (OSCD RGB : FC-EF ≈ 48,9 %, à vérifier)", "Méthodes"],
  ["[6]", "Detecting Urban Changes with Recurrent Neural Networks from Multitemporal Sentinel-2 Data", "M. Papadomanolaki, S. Verma, M. Vakalopoulou, S. Gupta, K. Karantzalos", "2019", "OSCD + dates Sentinel-2 supplémentaires", "U-Net + LSTM convolutifs", "Modélisation temporelle multi-dates", "Exactitude globale > 95 % ; F1 (+1,5 % avec LSTM)", "Méthodes"],
  ["[7]", "A Spatial-Temporal Attention-Based Method and a New Dataset for Remote Sensing Image Change Detection", "H. Chen, Z. Shi", "2020", "LEVIR-CD (créé) : 637 paires Google Earth 1024², 0,5 m", "STANet (siamois + attention)", "Attention spatio-temporelle multi-échelle", "F1 : 83,9 → 87,3 % avec le module d'attention", "Méthodes"],
  ["[8]", "The Multi-Temporal Urban Development SpaceNet Dataset", "A. Van Etten et al.", "2021", "SpaceNet 7 / MUDS : 101 séries PlanetScope ≈ 4 m, 2017 – 2020", "Algorithme de référence (segmentation + suivi)", "Détection et suivi de bâtiments", "SCOT (suivi + changement)", "Benchmarks"],
  ["[9]", "A Transformer-Based Siamese Network for Change Detection (ChangeFormer)", "W. G. C. Bandara, V. M. Patel", "2022", "LEVIR-CD ; DSIFN-CD", "ChangeFormer (encodeur transformer + décodeur MLP)", "Réseau siamois à attention", "F1, IoU, OA (LEVIR-CD : F1 90,4 %, IoU 82,5 %)", "Méthodes"],
  ["[10]", "Semi-Supervised Urban Change Detection Using Multi-Modal Sentinel-1 SAR and Sentinel-2 MSI Data", "S. Hafner, Y. Ban, A. Nascetti", "2023", "SpaceNet 7 enrichi avec Sentinel-1 et Sentinel-2", "Réseau siamois multimodal", "Apprentissage semi-supervisé, fusion SAR + optique", "F1 (voir tableaux de l'article)", "Benchmarks"],
  ["[11]", "Urban expansion and densification analysis of large Moroccan cities from 1994 to 2024: A case study of Rabat, Casablanca, and Marrakech", "D. Hidalgo García, H. Rezapouraghdam, M. Tahiri, J. M. Rodríguez Bulnes, R. López Cantero", "2025", "Landsat 1994 – 2024 ; température de surface (LST)", "Fonction de densité urbaine en S inversé", "Analyse spatio-temporelle, corrélation densité – LST", "Taux d'expansion 5 – 9 %/an ; corrélation densité – LST", "Maroc"],
  ["[12]", "Supervised Machine Learning Algorithms for Land Cover Classification in Casablanca, Morocco", "H. Ouchra, A. Belangour, A. Erraissi", "2024", "Landsat 8 OLI, 2021, Earth Engine ; NDVI, MNDWI, BSI, NDBI", "SVM, RF, CART, distance minimale, arbre de décision, Gradient Tree Boost", "Classification supervisée par pixel", "OA / kappa : RF 95,42 % / 0,94 ; SVM 83 % / 0,78", "Maroc"],
  ["[13]", "Comparative Analysis of Machine Learning Algorithms for LULC Mapping: Case Study of Berrechid-Settat Region, Morocco", "Laalaoui, El Assaoui, Ouahine", "2025", "Landsat 7 ETM+ et 8 OLI : 2010, 2015, 2023 ; Earth Engine", "RF, arbre de décision, SVM", "Classification supervisée en 5 classes", "OA / kappa : RF 91,84 % / 0,86 (2023)", "Maroc"],
  ["[14]", "Spatio-Temporal Analysis of Urban Expansion and Its Impact on Agricultural Land in the Casablanca Metropolitan Periphery", "B. Nakhili, M. Chikhaoui, Y. Hmimsa, M. El Janati, I. El Ouadi, I. Medarhri, F. Hakimi", "2026", "Landsat 7 (2015) et 8 (2025), 30 m, rayon 40 km", "KNN retenu (comparé à RF, SVM, distance minimale)", "Classification QGIS-SCP ; indices AUER et UEII", "OA, kappa, précisions utilisateur / producteur (valeurs dans l'article)", "Maroc"],
];
const part3 = [
  h1("4. Tableau comparatif des travaux"),
  p("Les valeurs proviennent des résumés et pages des articles ; celles marquées « à vérifier » doivent être contrôlées dans le texte intégral avant citation."),
  table(["N°", "Titre de l'article", "Auteurs", "Année", "Données / dataset", "Modèle(s)", "Algorithme / méthode", "Métriques (résultats)", "Axe"],
    rows, [520, 2500, 1900, 600, 2150, 1850, 1750, 2300, 1000], 15),
  p([it("Axe : Données = plateformes et données ; Méthodes = segmentation et changement (IA) ; Benchmarks = jeux multi-temporels ; Maroc = études locales. Notre projet : Sentinel-2 + Dynamic World (Earth Engine), U-Net, comparaison post-classification, IoU / F1, Casablanca et Berrechid.")], { spacing: { before: 120 } }),
];

// ---------------------------------------------------------------- 5. references (IEEE style)
const refs = [
  "O. Ronneberger, P. Fischer, T. Brox, « U-Net: Convolutional Networks for Biomedical Image Segmentation », MICCAI 2015, LNCS 9351, Springer, 2015. doi:10.1007/978-3-319-24574-4_28",
  "N. Gorelick, M. Hancher, M. Dixon, S. Ilyushchenko, D. Thau, R. Moore, « Google Earth Engine: Planetary-scale geospatial analysis for everyone », Remote Sensing of Environment, vol. 202, pp. 18–27, 2017. doi:10.1016/j.rse.2017.06.031",
  "C. F. Brown et al., « Dynamic World, Near real-time global 10 m land use land cover mapping », Scientific Data, vol. 9, 2022. doi:10.1038/s41597-022-01307-4",
  "R. Caye Daudt, B. Le Saux, A. Boulch, Y. Gousseau, « Urban Change Detection for Multispectral Earth Observation Using Convolutional Neural Networks », IGARSS 2018. doi:10.1109/IGARSS.2018.8518015",
  "R. Caye Daudt, B. Le Saux, A. Boulch, « Fully Convolutional Siamese Networks for Change Detection », ICIP 2018, pp. 4063–4067. doi:10.1109/ICIP.2018.8451652",
  "M. Papadomanolaki, S. Verma, M. Vakalopoulou, S. Gupta, K. Karantzalos, « Detecting Urban Changes with Recurrent Neural Networks from Multitemporal Sentinel-2 Data », IGARSS 2019, pp. 214–217. doi:10.1109/IGARSS.2019.8900330",
  "H. Chen, Z. Shi, « A Spatial-Temporal Attention-Based Method and a New Dataset for Remote Sensing Image Change Detection », Remote Sensing, vol. 12, no. 10, 1662, 2020. doi:10.3390/rs12101662",
  "A. Van Etten et al., « The Multi-Temporal Urban Development SpaceNet Dataset », CVPR 2021. arXiv:2102.04420",
  "W. G. C. Bandara, V. M. Patel, « A Transformer-Based Siamese Network for Change Detection », IGARSS 2022. arXiv:2201.01293",
  "S. Hafner, Y. Ban, A. Nascetti, « Semi-Supervised Urban Change Detection Using Multi-Modal Sentinel-1 SAR and Sentinel-2 MSI Data », Remote Sensing, vol. 15, no. 21, 5135, 2023. doi:10.3390/rs15215135",
  "D. Hidalgo García, H. Rezapouraghdam, M. Tahiri, J. M. Rodríguez Bulnes, R. López Cantero, « Urban expansion and densification analysis of large Moroccan cities from 1994 to 2024: A case study of Rabat, Casablanca, and Marrakech », Environment and Planning B: Urban Analytics and City Science, vol. 53, no. 6, 2025. doi:10.1177/23998083251385281",
  "H. Ouchra, A. Belangour, A. Erraissi, « Supervised Machine Learning Algorithms for Land Cover Classification in Casablanca, Morocco », Ingénierie des Systèmes d'Information, vol. 29, no. 1, pp. 377–387, 2024. doi:10.18280/isi.290137",
  "Laalaoui, El Assaoui, Ouahine, « Comparative Analysis of Machine Learning Algorithms for Land Use and Land Cover Mapping: Case Study of Berrechid-Settat Region, Morocco », Geography, Environment, Sustainability, vol. 18, no. 4, pp. 158–170, 2025. doi:10.24057/2071-9388-2025-3980",
  "B. Nakhili, M. Chikhaoui, Y. Hmimsa, M. El Janati, I. El Ouadi, I. Medarhri, F. Hakimi, « Spatio-Temporal Analysis of Urban Expansion and Its Impact on Agricultural Land in the Casablanca Metropolitan Periphery », Urban Science, vol. 10, no. 4, 207, 2026. doi:10.3390/urbansci10040207",
];
const part4 = [
  h1("5. Références"),
  ...refs.map((s, i) => new Paragraph({ spacing: { after: 100 }, indent: { left: 567, hanging: 567 }, children: [r(`[${i + 1}]\t`, { size: 20 }), r(s, { size: 20 })] })),
];

// ---------------------------------------------------------------- document
const footer = new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [
  new TextRun({ text: "État de l’art — urban-change-app — page ", font: FONT, size: 16, color: "808080" }),
  new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 16, color: "808080" })] })] });
const portrait = { size: { width: 11906, height: 16838 }, margin: { top: 1134, bottom: 1134, left: 1134, right: 1134 } };
const doc = new Document({
  creator: "Yahia Ez-Zemmouri", title: "État de l'art — Détection du changement urbain",
  styles: { default: { document: { run: { font: FONT, size: 22 } } }, paragraphStyles: [
    { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 30, bold: true, color: BLUE }, paragraph: { spacing: { before: 360, after: 160 }, keepNext: true, outlineLevel: 0 } },
    { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 24, bold: true, color: "2E75B6" }, paragraph: { spacing: { before: 240, after: 100 }, keepNext: true, outlineLevel: 1 } } ] },
  numbering: { config: numbering },
  sections: [
    { properties: { titlePage: true, page: portrait }, footers: { first: new Footer({ children: [] }), default: footer }, children: [...cover, ...part1, ...part2] },
    { properties: { page: { size: { width: 11906, height: 16838, orientation: PageOrientation.LANDSCAPE }, margin: portrait.margin } }, footers: { default: footer }, children: part3 },
    { properties: { page: portrait }, footers: { default: footer }, children: part4 },
  ],
});
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(process.argv[2], buf); console.log("written", process.argv[2]); });
