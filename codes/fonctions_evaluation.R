# =============================================================================
#  Fonctions d'évaluation communes à toute l'équipe
#  À charger au début de chaque fichier de modélisation avec :
#     source("fonctions_evaluation.R")
#  Toutes les métriques sont calculées de la même façon pour tous les modèles,
#  ce qui permet de les comparer à la fin.
# =============================================================================

library(pROC)

# -----------------------------------------------------------------------------
# Seuil de Youden : seuil de probabilité qui maximise sensibilité + spécificité.
# À calculer sur le jeu d'APPRENTISSAGE, puis à appliquer tel quel au test.
#   y_vrai : facteur "Negative" / "Positive"
#   proba  : probabilités prédites d'être "Positive"
# -----------------------------------------------------------------------------
seuil_youden <- function(y_vrai, proba) {
  courbe <- roc(y_vrai, proba, levels = c("Negative", "Positive"),
                direction = "<", quiet = TRUE)
  meilleur <- coords(courbe, "best", best.method = "youden", ret = "threshold")
  as.numeric(meilleur$threshold[1])
}

# -----------------------------------------------------------------------------
# Toutes les métriques d'un modèle de classification binaire.
#   nom_modele : nom court du modèle (ex. "ESR1 seul")
#   y_vrai     : facteur "Negative" / "Positive" (vrai statut ER)
#   proba      : probabilités prédites d'être "Positive"
#   seuil      : seuil au-dessus duquel on prédit "Positive"
#   etape      : étape du projet (ex. "4-5")
# La classe "positive" des métriques est ER+.
# -----------------------------------------------------------------------------
evaluer <- function(nom_modele, y_vrai, proba, seuil = 0.5, etape = "") {

  y <- as.numeric(y_vrai == "Positive")   # 1 = ER+, 0 = ER-
  prediction <- as.numeric(proba >= seuil)
  n <- length(y)

  # Matrice de confusion
  VP <- sum(prediction == 1 & y == 1)   # vrais positifs
  VN <- sum(prediction == 0 & y == 0)   # vrais négatifs
  FP <- sum(prediction == 1 & y == 0)   # faux positifs
  FN <- sum(prediction == 0 & y == 1)   # faux négatifs

  # Métriques à seuil
  sensibilite <- VP / (VP + FN)          # rappel des ER+
  specificite <- VN / (VN + FP)          # rappel des ER-
  vpp <- VP / (VP + FP)                  # valeur prédictive positive (précision)
  vpn <- VN / (VN + FN)                  # valeur prédictive négative
  accuracy <- (VP + VN) / n
  balanced_accuracy <- (sensibilite + specificite) / 2
  f1 <- 2 * vpp * sensibilite / (vpp + sensibilite)
  mcc <- (VP * VN - FP * FN) /
    sqrt((VP + FP) * (VP + FN) * (VN + FP) * (VN + FN))

  # Kappa de Cohen : accord au-delà du hasard
  accord_hasard <- ((VP + FP) * (VP + FN) + (FN + VN) * (FP + VN)) / n^2
  kappa <- (accuracy - accord_hasard) / (1 - accord_hasard)

  # Métriques sans seuil (sur les probabilités)
  courbe <- roc(y_vrai, proba, levels = c("Negative", "Positive"),
                direction = "<", quiet = TRUE)
  auc_valeur <- as.numeric(auc(courbe))
  auc_ic <- as.numeric(ci.auc(courbe))   # borne basse, AUC, borne haute (95 %)

  brier <- mean((proba - y)^2)
  p <- pmin(pmax(proba, 1e-15), 1 - 1e-15)   # évite log(0)
  log_loss <- -mean(y * log(p) + (1 - y) * log(1 - p))

  data.frame(
    etape = etape,
    modele = nom_modele,
    n = n, n_ER_neg = sum(y == 0), n_ER_pos = sum(y == 1),
    seuil = round(seuil, 4),
    VP = VP, VN = VN, FP = FP, FN = FN,
    AUC = round(auc_valeur, 4),
    AUC_IC_bas = round(auc_ic[1], 4), AUC_IC_haut = round(auc_ic[3], 4),
    accuracy = round(accuracy, 4),
    balanced_accuracy = round(balanced_accuracy, 4),
    sensibilite = round(sensibilite, 4),
    specificite = round(specificite, 4),
    VPP = round(vpp, 4), VPN = round(vpn, 4),
    F1 = round(f1, 4), MCC = round(mcc, 4), kappa = round(kappa, 4),
    brier = round(brier, 4), log_loss = round(log_loss, 4)
  )
}
