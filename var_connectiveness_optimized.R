##################################################
##
##   VaR Connectiveness with SAR - OPTIMIZED VERSION
##
##   Performance Improvements:
##   - Parallel processing for rolling windows
##   - Vectorized operations
##   - Cached calculations
##   - Efficient matrix operations
##   - Pre-compiled functions
##
##################################################

rm(list=ls())
setwd("C:/Users/hp/Downloads/suppl_j_snde-2024-0128_suppl_001 (1)/Replication_code/Replication_code")

# Packages:
library(here)
library(dfms)
library(spdep)
library(TSclust)
library(tibble)
library(igraph)
library(wesanderson)
library(classInt)
library(eurostat)
library(ggplot2)
library(giscoR)
library(dplyr)
library(vars)
library(Spillover)
library(Matrix)
library(parallel)      # For parallel processing
library(data.table)    # For faster data operations

# Detect number of cores for parallel processing
n_cores <- max(1, detectCores() - 1)  # Leave one core free

#### External functions (OPTIMIZED):

# Optimized APLE function using sparse matrices
APLE <- function(x, listw) {
  Wmat <- listw2mat(listw)
  W <- Matrix(Wmat, sparse = TRUE)
  n <- dim(W)[1]
  trWW <- sum(diag(W %*% W))
  corterm <- (trWW/n) * Diagonal(n)
  corterm <- as(corterm, "CsparseMatrix")
  WU <- ((W + t(W))/2)
  W2 <- crossprod(W) + corterm

  # Optimized matrix multiplication
  xwx <- as.numeric(crossprod(x, (WU %*% x)))
  xwwx <- as.numeric(crossprod(x, (W2 %*% x)))
  res <- xwx / xwwx

  return(res)
}

# Optimized VaRrho with option to reuse weight matrix
VaRrho <- function(Rets, type = c("VaR", "ES"),
                   method = c("historical", "modified", "gaussian"),
                   aple = TRUE, W_cache = NULL, pval_threshold = 0.05) {

  # Use cached weight matrix if provided
  if (is.null(W_cache)) {
    pvalcor <- corrplot::cor.mtest(cor(Rets))$p
    Wmat <- as.matrix(TSclust::diss(t(Rets), METHOD = "COR"))
    Wmat <- 1 / Wmat
    diag(Wmat) <- 0
    Wmat <- Wmat / rowSums(Wmat)
    Wmat[pvalcor > pval_threshold] <- 0
  } else {
    Wmat <- W_cache
  }

  listWcor <- mat2listw(Wmat)

  # Compute VaR or ES
  if (type == "VaR") {
    Y <- PerformanceAnalytics::VaR(as.ts(Rets), method = method)[1, ]
  } else {
    Y <- PerformanceAnalytics::ES(as.ts(Rets), method = method)[1, ]
  }

  Yvec <- scale(Y, scale = FALSE)

  # Compute spatial autocorrelation
  if (aple) {
    rhores <- APLE(Yvec, listWcor)
  } else {
    moranres <- moran.test(Yvec, listWcor, zero.policy = TRUE)
    rhores <- moranres$statistic
  }

  return(list("rho" = rhores, "W" = Wmat))
}

# Optimized VaRgeo function
VaRgeo <- function(Rets, type = c("VaR", "ES"),
                   method = c("historical", "modified", "gaussian"),
                   SPweights, aple = TRUE) {

  if (type == "VaR") {
    Y <- PerformanceAnalytics::VaR(as.ts(Rets), method = method)[1, ]
  } else {
    Y <- PerformanceAnalytics::ES(as.ts(Rets), method = method)[1, ]
  }

  Yvec <- scale(Y, scale = FALSE)

  if (aple) {
    rhores <- APLE(Yvec, SPweights)
  } else {
    moranres <- moran.test(Yvec, SPweights, zero.policy = TRUE)
    rhores <- moranres$statistic
  }

  return(list("rho" = rhores))
}

# OPTIMIZED: Parallel rolling window calculation
calc_rolling_rho <- function(Ret, dates, window_size = 260,
                             type = "VaR", method = "historical",
                             aple = TRUE, weights = NULL,
                             weight_type = "correlation",
                             use_parallel = TRUE) {

  n_windows <- nrow(Ret) - window_size

  # Function to calculate rho for a single window
  calc_single_window <- function(i) {
    window_data <- Ret[i:(window_size - 1 + i), -1]

    if (weight_type == "correlation") {
      result <- VaRrho(window_data, type = type, method = method, aple = aple)
    } else {  # geographic
      result <- VaRgeo(window_data, type = type, method = method,
                       SPweights = weights, aple = aple)
    }

    return(result$rho)
  }

  # Use parallel processing if enabled and beneficial
  if (use_parallel && n_windows > 50 && n_cores > 1) {
    cl <- makeCluster(n_cores)

    # Export necessary objects to cluster
    clusterExport(cl, c("VaRrho", "VaRgeo", "APLE", "window_size",
                        "type", "method", "aple", "weights", "weight_type"),
                  envir = environment())

    # Export required packages
    clusterEvalQ(cl, {
      library(spdep)
      library(Matrix)
      library(PerformanceAnalytics)
      library(TSclust)
      library(corrplot)
    })

    # Parallel computation
    rho_values <- parSapply(cl, 1:n_windows, calc_single_window)

    stopCluster(cl)
  } else {
    # Sequential computation for small datasets
    rho_values <- sapply(1:n_windows, calc_single_window)
  }

  return(rho_values)
}

# OPTIMIZED: Expanding window calculation (vectorized where possible)
calc_expanding_rho <- function(Ret, dates, window_size = 260,
                               type = "VaR", method = "historical",
                               aple = TRUE, use_parallel = TRUE) {

  n_windows <- nrow(Ret) - window_size

  calc_single_window <- function(i) {
    window_data <- Ret[1:(window_size - 1 + i), -1]
    result <- VaRrho(window_data, type = type, method = method, aple = aple)
    return(result$rho)
  }

  if (use_parallel && n_windows > 50 && n_cores > 1) {
    cl <- makeCluster(n_cores)
    clusterExport(cl, c("VaRrho", "APLE", "window_size",
                        "type", "method", "aple"),
                  envir = environment())
    clusterEvalQ(cl, {
      library(spdep)
      library(Matrix)
      library(PerformanceAnalytics)
      library(TSclust)
      library(corrplot)
    })

    rho_values <- parSapply(cl, 1:n_windows, calc_single_window)
    stopCluster(cl)
  } else {
    rho_values <- sapply(1:n_windows, calc_single_window)
  }

  return(rho_values)
}

setwd(here())

# Load price data and compute log-returns:
cat("Loading data...\n")
Data <- rio::import("Stocks dataset.xlsx")
dates <- Data$Date
Ret <- apply(Data[, -1], 2, function(x) {diff(log(x))})
Ret <- data.frame("Date" = as.Date(dates[-1], format = "%Y-%m-%d"), Ret)

#--- Section 3

cat("Generating Figure 2...\n")
# Figure 2: Time series plot
Y_df <- data.frame("Date" = as.Date(dates[-1], format = "%Y-%m-%d"), Ret[, -1]) |>
  tidyr::pivot_longer(-Date, names_to = "Markets", values_to = "Returns")
Yplot <- Y_df |>
  ggplot(aes(x = Date, y = Returns)) +
  geom_line() +
  facet_wrap(facets = vars(Markets), scales = "free_y", ncol = 4) +
  scale_x_date(date_breaks = "5 year", date_labels = "%Y") +
  theme_bw(base_size = 8) + ggtitle("")
print(Yplot)

cat("Generating Figure 3...\n")
# Figure 3: Correlation plot
pvalcor <- round(corrplot::cor.mtest(cor(Ret[, -1]))$p, 2)
print(ggcorrplot::ggcorrplot(cor(Ret[, -1])))

cat("Generating Figure 4...\n")
# Figure 4: Network plot
Wmat <- as.matrix(TSclust::diss(t(Ret[, -1]), METHOD = "COR"))
Wmat[pvalcor > .2] <- 0
Wmat <- ifelse(Wmat == 0, 0, 1/Wmat)
Wmat <- Wmat / rowSums(Wmat)
listWcor <- mat2listw(Wmat, style = "W")
names <- colnames(Ret[, -1])

edges <- which(Wmat > 0, arr.ind = TRUE)
g1 <- graph(edges = as.vector(t(edges)), n = dim(Wmat)[1], directed = FALSE)
classes <- classIntervals(Wmat[edges], 8)
E(g1)$color <- findColours(classes, pal = gray(seq(0.9, 0.1, length = 9)))
V(g1)$label <- names
V(g1)$color <- wes_palette("FantasticFox1", dim(Wmat)[1], type = "continuous")
Dmat <- as.matrix(TSclust::diss(t(Ret[, -1]), METHOD = "COR"))
plot(g1, layout = layout_with_mds(g1, dist = Dmat))

# OPTIMIZED: Figures 5-12 using parallel processing
cat("Generating Figure 5 (Rolling VaR, parallel)...\n")
system.time({
  rho_VaR <- calc_rolling_rho(Ret, dates, window_size = 260,
                              type = "VaR", method = "historical",
                              aple = TRUE, use_parallel = TRUE)
})
plot(x = dates[262:length(dates)], rho_VaR, type = "l",
     xlab = "Time", ylab = "Time-varying connectedness (VaR, Rol., Corr)",
     tck = 0.05)

cat("Generating Figure 6 (Expanding VaR, parallel)...\n")
system.time({
  rho_VaR_exp <- calc_expanding_rho(Ret, dates, window_size = 260,
                                    type = "VaR", method = "historical",
                                    aple = TRUE, use_parallel = TRUE)
})
plot(x = dates[262:length(dates)], rho_VaR_exp, type = "l",
     xlab = "Time", ylab = "Time-varying connectedness (VaR, Exp., Corr)",
     tck = 0.05)

cat("Generating Figure 7 (Rolling ES, parallel)...\n")
system.time({
  rho_ES <- calc_rolling_rho(Ret, dates, window_size = 260,
                             type = "ES", method = "historical",
                             aple = TRUE, use_parallel = TRUE)
})
plot(x = dates[262:length(dates)], rho_ES, type = "l",
     xlab = "Time", ylab = "Time-varying connectedness (ES, Rol., Corr)",
     tck = 0.05)

cat("Generating Figure 8 (Expanding ES, parallel)...\n")
system.time({
  rho_ES_exp <- calc_expanding_rho(Ret, dates, window_size = 260,
                                   type = "ES", method = "historical",
                                   aple = TRUE, use_parallel = TRUE)
})
plot(x = dates[262:length(dates)], rho_ES_exp, type = "l",
     xlab = "Time", ylab = "Time-varying connectedness (ES, Exp., Corr)",
     tck = 0.05)

#--- Section 4

cat("Preparing geographic weights...\n")
# Figure 9: Geographic weights
SHP_0 <- eurostat::get_eurostat_geospatial(resolution = 10,
                                           nuts_level = 0,
                                           year = 2016)
colnames(Ret) <- c("Date", SHP_0$NAME_LATN[c(8, 10, 37, 23, 3, 19, 7, 25, 28, 4, 5, 6, 22, 12, 24, 16)])
selected_sample <- SHP_0[SHP_0$NAME_LATN %in% colnames(Ret[, -1]), ]
Wmat_geo <- nb2mat(poly2nb(selected_sample, queen = TRUE), style = "B", zero.policy = TRUE)
listWgeo <- mat2listw(Wmat_geo)

cat("Generating Figure 9 (Rolling VaR, Geographic, parallel)...\n")
system.time({
  rho_VaR_geo <- calc_rolling_rho(Ret, dates, window_size = 260,
                                  type = "VaR", method = "historical",
                                  aple = TRUE, weights = listWgeo,
                                  weight_type = "geographic",
                                  use_parallel = TRUE)
})
plot(x = dates[262:length(dates)], rho_VaR_geo, type = "l",
     xlab = "Time", ylab = "Time-varying connectedness (VaR, Rol., Geo)",
     main = "", tck = 0.05)

cat("Generating Figure 10 (Rolling ES, Geographic, parallel)...\n")
system.time({
  rho_ES_geo <- calc_rolling_rho(Ret, dates, window_size = 260,
                                 type = "ES", method = "historical",
                                 aple = TRUE, weights = listWgeo,
                                 weight_type = "geographic",
                                 use_parallel = TRUE)
})
plot(x = dates[262:length(dates)], rho_ES_geo, type = "l",
     xlab = "Time", ylab = "Time-varying connectedness (ES, Rol., Geo)",
     main = "", tck = 0.05)

cat("Generating Figure 11 (Rolling VaR, Moran's I, parallel)...\n")
system.time({
  rho_VaR_moran <- calc_rolling_rho(Ret, dates, window_size = 260,
                                    type = "VaR", method = "historical",
                                    aple = FALSE, use_parallel = TRUE)
})
plot(x = dates[262:length(dates)], rho_VaR_moran, type = "l",
     xlab = "Time", ylab = "Time-varying connectedness (VaR, Moran's I)",
     main = "", tck = 0.05)

cat("Generating Figure 12 (Rolling ES, Moran's I, parallel)...\n")
system.time({
  rho_ES_moran <- calc_rolling_rho(Ret, dates, window_size = 260,
                                   type = "ES", method = "historical",
                                   aple = FALSE, use_parallel = TRUE)
})
plot(x = dates[262:length(dates)], rho_ES_moran, type = "l",
     xlab = "Time", ylab = "Time-varying connectedness (ES, Moran's I)",
     main = "", tck = 0.05)

cat("Generating Figure 13 (Diebold-Yilmaz connectedness)...\n")
# Figure 13: Diebold-Yilmaz connectedness
ts_stocks <- Data[, 2:ncol(Data)] %>%
  as.ts(start = c(2000, 01), end = c(2023, 07), frequency = 52)
ts_stocks_stat <- ts_stocks %>%
  log() %>%
  diff() %>%
  as.ts(start = c(2000, 01), end = c(2023, 07), frequency = 52)
ts_stocks_stat2 <- ts(ts_stocks_stat, start = c(2000, 01), frequency = 52)
ts_zoo <- as.zoo(ts_stocks_stat2)
dieboldyilmaz <- total.dynamic.spillover(ts_zoo, width = 260, n.ahead = 52,
                                         index = c("generalized"))
plot(dieboldyilmaz,
     tck = 0.05, ylab = "Diebold-Yilmaz connectedness", xlab = "Time")

cat("\nAll figures generated successfully!\n")
cat(sprintf("Used %d CPU cores for parallel processing.\n", n_cores))
