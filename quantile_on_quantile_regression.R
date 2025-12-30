##################################################
##
##   Quantile-on-Quantile (QQ) Regression
##
##   Based on Sim & Zhou (2015) methodology
##
##   This implementation allows analyzing the relationship
##   between variables across different quantile levels
##   of both dependent and independent variables.
##
##   Author: Quantile Analysis Module
##   Version: 1.0
##
##################################################

rm(list = ls())

# Required packages
required_packages <- c(
  "quantreg",      # Quantile regression
  "splines",       # B-spline basis
  "ggplot2",       # Visualization
  "plotly",        # 3D visualization
  "parallel",      # Parallel processing
  "doParallel",    # Parallel backend
  "foreach",       # Parallel loops
  "reshape2",      # Data reshaping
  "viridis",       # Color palettes
  "gridExtra",     # Grid arrangements
  "np"             # Nonparametric methods (optional)
)

# Install and load packages
install_if_missing <- function(pkg) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    install.packages(pkg, repos = "https://cloud.r-project.org/")
  }
  library(pkg, character.only = TRUE)
}

invisible(sapply(required_packages, install_if_missing))

# Set number of cores for parallel processing
n_cores <- max(1, parallel::detectCores() - 1)

##################################################
##  CORE QQ REGRESSION FUNCTIONS
##################################################

#' Quantile-on-Quantile Regression
#'
#' @param y Dependent variable (numeric vector)
#' @param x Independent variable (numeric vector)
#' @param tau_y Quantiles of Y to estimate (default: 0.05 to 0.95)
#' @param tau_x Quantiles of X for conditioning (default: 0.05 to 0.95)
#' @param bandwidth Bandwidth for local estimation (default: 0.05)
#' @param method Estimation method: "local_linear" or "spline"
#' @param n_splines Number of B-spline basis functions (for spline method)
#' @param parallel Use parallel processing (default: TRUE)
#'
#' @return A list containing:
#'   - beta0: Intercept matrix (tau_y x tau_x)
#'   - beta1: Slope matrix (tau_y x tau_x)
#'   - tau_y: Y quantile grid
#'   - tau_x: X quantile grid
#'   - x_quantiles: Actual X values at quantiles
#'   - fitted_values: Fitted quantile functions
#'
qq_regression <- function(y, x,
                          tau_y = seq(0.05, 0.95, by = 0.05),
                          tau_x = seq(0.05, 0.95, by = 0.05),
                          bandwidth = 0.05,
                          method = c("local_linear", "spline"),
                          n_splines = 5,
                          parallel = TRUE) {

  method <- match.arg(method)

  # Data validation
  if (length(y) != length(x)) {
    stop("y and x must have the same length")
  }

  n <- length(y)
  n_tau_y <- length(tau_y)
  n_tau_x <- length(tau_x)

  # Calculate X quantiles
  x_quantiles <- quantile(x, probs = tau_x)

  # Initialize result matrices
  beta0_mat <- matrix(NA, nrow = n_tau_y, ncol = n_tau_x)
  beta1_mat <- matrix(NA, nrow = n_tau_y, ncol = n_tau_x)

  rownames(beta0_mat) <- rownames(beta1_mat) <- paste0("tau_y_", tau_y)
  colnames(beta0_mat) <- colnames(beta1_mat) <- paste0("tau_x_", tau_x)

  # Function to estimate QQ regression at a single point
  estimate_qq_point <- function(j, i) {
    tau_y_val <- tau_y[i]
    x_q <- x_quantiles[j]

    # Kernel weights (Gaussian kernel)
    u <- (x - x_q) / (bandwidth * sd(x))
    weights <- dnorm(u)
    weights <- weights / sum(weights)

    # Weighted quantile regression
    tryCatch({
      if (method == "local_linear") {
        # Local linear estimation
        x_centered <- x - x_q
        fit <- quantreg::rq(y ~ x_centered,
                           tau = tau_y_val,
                           weights = weights)

        return(c(coef(fit)[1], coef(fit)[2]))
      } else {
        # B-spline estimation
        basis <- splines::bs(x, df = n_splines)
        fit <- quantreg::rq(y ~ basis,
                           tau = tau_y_val,
                           weights = weights)

        # Predict at x_q
        pred_basis <- predict(basis, newx = x_q)
        beta0 <- coef(fit)[1] + sum(coef(fit)[-1] * pred_basis)

        # Numerical derivative for slope
        eps <- 0.01 * sd(x)
        pred_basis_plus <- predict(basis, newx = x_q + eps)
        pred_basis_minus <- predict(basis, newx = x_q - eps)

        y_plus <- coef(fit)[1] + sum(coef(fit)[-1] * pred_basis_plus)
        y_minus <- coef(fit)[1] + sum(coef(fit)[-1] * pred_basis_minus)

        beta1 <- (y_plus - y_minus) / (2 * eps)

        return(c(beta0, beta1))
      }
    }, error = function(e) {
      return(c(NA, NA))
    })
  }

  # Main estimation loop
  if (parallel && n_cores > 1) {
    # Parallel processing
    cl <- makeCluster(n_cores)
    registerDoParallel(cl)

    # Export required objects
    clusterExport(cl, c("y", "x", "tau_y", "tau_x", "x_quantiles",
                        "bandwidth", "method", "n_splines"),
                  envir = environment())
    clusterEvalQ(cl, {
      library(quantreg)
      library(splines)
    })

    # Create grid of all combinations
    grid <- expand.grid(j = 1:n_tau_x, i = 1:n_tau_y)

    results <- foreach(k = 1:nrow(grid),
                       .combine = rbind,
                       .packages = c("quantreg", "splines")) %dopar% {
      j <- grid$j[k]
      i <- grid$i[k]

      tau_y_val <- tau_y[i]
      x_q <- x_quantiles[j]

      # Kernel weights
      u <- (x - x_q) / (bandwidth * sd(x))
      weights <- dnorm(u)
      weights <- weights / sum(weights)

      tryCatch({
        x_centered <- x - x_q
        fit <- quantreg::rq(y ~ x_centered,
                           tau = tau_y_val,
                           weights = weights)
        c(i, j, coef(fit)[1], coef(fit)[2])
      }, error = function(e) {
        c(i, j, NA, NA)
      })
    }

    stopCluster(cl)

    # Fill matrices
    for (k in 1:nrow(results)) {
      i <- results[k, 1]
      j <- results[k, 2]
      beta0_mat[i, j] <- results[k, 3]
      beta1_mat[i, j] <- results[k, 4]
    }

  } else {
    # Sequential processing
    for (j in 1:n_tau_x) {
      for (i in 1:n_tau_y) {
        result <- estimate_qq_point(j, i)
        beta0_mat[i, j] <- result[1]
        beta1_mat[i, j] <- result[2]
      }
    }
  }

  # Return results
  return(list(
    beta0 = beta0_mat,
    beta1 = beta1_mat,
    tau_y = tau_y,
    tau_x = tau_x,
    x_quantiles = x_quantiles,
    y = y,
    x = x,
    bandwidth = bandwidth,
    method = method
  ))
}

#' Bootstrap Confidence Intervals for QQ Regression
#'
#' @param qq_result Result from qq_regression()
#' @param n_boot Number of bootstrap replications
#' @param conf_level Confidence level (default: 0.95)
#' @param parallel Use parallel processing
#'
#' @return List with lower and upper confidence bounds
#'
qq_bootstrap <- function(qq_result,
                         n_boot = 200,
                         conf_level = 0.95,
                         parallel = TRUE) {

  y <- qq_result$y
  x <- qq_result$x
  n <- length(y)

  tau_y <- qq_result$tau_y
  tau_x <- qq_result$tau_x
  bandwidth <- qq_result$bandwidth
  method <- qq_result$method

  n_tau_y <- length(tau_y)
  n_tau_x <- length(tau_x)

  # Storage for bootstrap results
  beta1_boot <- array(NA, dim = c(n_tau_y, n_tau_x, n_boot))

  cat("Running bootstrap with", n_boot, "replications...\n")

  if (parallel && n_cores > 1) {
    cl <- makeCluster(n_cores)
    registerDoParallel(cl)

    clusterExport(cl, c("y", "x", "tau_y", "tau_x", "bandwidth",
                        "method", "qq_regression", "n"),
                  envir = environment())
    clusterEvalQ(cl, {
      library(quantreg)
      library(splines)
    })

    results <- foreach(b = 1:n_boot,
                       .packages = c("quantreg", "splines")) %dopar% {
      # Bootstrap sample
      idx <- sample(1:n, n, replace = TRUE)
      y_boot <- y[idx]
      x_boot <- x[idx]

      # Estimate QQ regression
      tryCatch({
        qq_boot <- qq_regression(y_boot, x_boot,
                                tau_y = tau_y,
                                tau_x = tau_x,
                                bandwidth = bandwidth,
                                method = method,
                                parallel = FALSE)
        qq_boot$beta1
      }, error = function(e) {
        matrix(NA, nrow = length(tau_y), ncol = length(tau_x))
      })
    }

    stopCluster(cl)

    for (b in 1:n_boot) {
      beta1_boot[, , b] <- results[[b]]
    }

  } else {
    for (b in 1:n_boot) {
      if (b %% 50 == 0) cat("Bootstrap iteration:", b, "\n")

      idx <- sample(1:n, n, replace = TRUE)
      y_boot <- y[idx]
      x_boot <- x[idx]

      tryCatch({
        qq_boot <- qq_regression(y_boot, x_boot,
                                tau_y = tau_y,
                                tau_x = tau_x,
                                bandwidth = bandwidth,
                                method = method,
                                parallel = FALSE)
        beta1_boot[, , b] <- qq_boot$beta1
      }, error = function(e) {
        beta1_boot[, , b] <- NA
      })
    }
  }

  # Calculate confidence intervals
  alpha <- 1 - conf_level

  beta1_lower <- apply(beta1_boot, c(1, 2), quantile,
                       probs = alpha/2, na.rm = TRUE)
  beta1_upper <- apply(beta1_boot, c(1, 2), quantile,
                       probs = 1 - alpha/2, na.rm = TRUE)
  beta1_se <- apply(beta1_boot, c(1, 2), sd, na.rm = TRUE)

  rownames(beta1_lower) <- rownames(beta1_upper) <- rownames(qq_result$beta1)
  colnames(beta1_lower) <- colnames(beta1_upper) <- colnames(qq_result$beta1)

  return(list(
    beta1_lower = beta1_lower,
    beta1_upper = beta1_upper,
    beta1_se = beta1_se,
    conf_level = conf_level
  ))
}

##################################################
##  VISUALIZATION FUNCTIONS
##################################################

#' 3D Surface Plot for QQ Regression Coefficients
#'
#' @param qq_result Result from qq_regression()
#' @param coef Which coefficient to plot: "beta0" or "beta1"
#' @param title Plot title
#'
#' @return plotly 3D surface plot
#'
plot_qq_3d <- function(qq_result,
                       coef = c("beta1", "beta0"),
                       title = "QQ Regression Coefficients") {

  coef <- match.arg(coef)

  z_mat <- if (coef == "beta1") qq_result$beta1 else qq_result$beta0

  fig <- plotly::plot_ly(
    x = qq_result$tau_x,
    y = qq_result$tau_y,
    z = z_mat,
    type = "surface",
    colorscale = "Viridis"
  ) %>%
    plotly::layout(
      title = title,
      scene = list(
        xaxis = list(title = "Quantile of X (τ_x)"),
        yaxis = list(title = "Quantile of Y (τ_y)"),
        zaxis = list(title = paste0(coef, " Coefficient"))
      )
    )

  return(fig)
}

#' Heatmap for QQ Regression Coefficients
#'
#' @param qq_result Result from qq_regression()
#' @param coef Which coefficient to plot: "beta0" or "beta1"
#' @param title Plot title
#'
#' @return ggplot2 heatmap
#'
plot_qq_heatmap <- function(qq_result,
                            coef = c("beta1", "beta0"),
                            title = "QQ Regression Coefficients") {

  coef <- match.arg(coef)

  z_mat <- if (coef == "beta1") qq_result$beta1 else qq_result$beta0

  # Melt matrix for ggplot
  df <- reshape2::melt(z_mat)
  names(df) <- c("tau_y", "tau_x", "value")
  df$tau_y <- qq_result$tau_y[as.numeric(gsub("tau_y_", "", df$tau_y))]
  df$tau_x <- qq_result$tau_x[as.numeric(gsub("tau_x_", "", df$tau_x))]

  p <- ggplot(df, aes(x = tau_x, y = tau_y, fill = value)) +
    geom_tile() +
    scale_fill_viridis(name = coef) +
    labs(
      x = expression(paste("Quantile of X (", tau[x], ")")),
      y = expression(paste("Quantile of Y (", tau[y], ")")),
      title = title
    ) +
    theme_minimal() +
    theme(
      plot.title = element_text(hjust = 0.5, size = 14),
      axis.text = element_text(size = 10),
      axis.title = element_text(size = 12)
    ) +
    coord_fixed()

  return(p)
}

#' Contour Plot for QQ Regression
#'
#' @param qq_result Result from qq_regression()
#' @param coef Which coefficient to plot
#' @param title Plot title
#'
#' @return ggplot2 contour plot
#'
plot_qq_contour <- function(qq_result,
                            coef = c("beta1", "beta0"),
                            title = "QQ Regression Contour") {

  coef <- match.arg(coef)

  z_mat <- if (coef == "beta1") qq_result$beta1 else qq_result$beta0

  df <- reshape2::melt(z_mat)
  names(df) <- c("tau_y", "tau_x", "value")

  # Extract numeric values
  df$tau_y <- qq_result$tau_y[as.numeric(factor(df$tau_y))]
  df$tau_x <- qq_result$tau_x[as.numeric(factor(df$tau_x))]

  p <- ggplot(df, aes(x = tau_x, y = tau_y, z = value)) +
    geom_contour_filled(bins = 15) +
    scale_fill_viridis_d(name = coef) +
    labs(
      x = expression(paste("Quantile of X (", tau[x], ")")),
      y = expression(paste("Quantile of Y (", tau[y], ")")),
      title = title
    ) +
    theme_minimal() +
    theme(
      plot.title = element_text(hjust = 0.5, size = 14)
    ) +
    coord_fixed()

  return(p)
}

#' Slice Plot: QQ coefficients at specific quantiles
#'
#' @param qq_result Result from qq_regression()
#' @param bootstrap_result Result from qq_bootstrap() (optional)
#' @param fixed_quantile Which quantile to fix ("x" or "y")
#' @param fixed_value Value of the fixed quantile
#'
#' @return ggplot2 line plot
#'
plot_qq_slice <- function(qq_result,
                          bootstrap_result = NULL,
                          fixed_quantile = c("x", "y"),
                          fixed_value = 0.5) {

  fixed_quantile <- match.arg(fixed_quantile)

  if (fixed_quantile == "x") {
    # Find closest tau_x
    idx <- which.min(abs(qq_result$tau_x - fixed_value))
    actual_fixed <- qq_result$tau_x[idx]

    df <- data.frame(
      tau = qq_result$tau_y,
      beta1 = qq_result$beta1[, idx]
    )

    if (!is.null(bootstrap_result)) {
      df$lower <- bootstrap_result$beta1_lower[, idx]
      df$upper <- bootstrap_result$beta1_upper[, idx]
    }

    x_label <- expression(paste("Quantile of Y (", tau[y], ")"))
    title <- paste0("β₁ at τ_x = ", round(actual_fixed, 2))

  } else {
    # Find closest tau_y
    idx <- which.min(abs(qq_result$tau_y - fixed_value))
    actual_fixed <- qq_result$tau_y[idx]

    df <- data.frame(
      tau = qq_result$tau_x,
      beta1 = qq_result$beta1[idx, ]
    )

    if (!is.null(bootstrap_result)) {
      df$lower <- bootstrap_result$beta1_lower[idx, ]
      df$upper <- bootstrap_result$beta1_upper[idx, ]
    }

    x_label <- expression(paste("Quantile of X (", tau[x], ")"))
    title <- paste0("β₁ at τ_y = ", round(actual_fixed, 2))
  }

  p <- ggplot(df, aes(x = tau, y = beta1)) +
    geom_line(color = "blue", size = 1) +
    geom_hline(yintercept = 0, linetype = "dashed", color = "gray50") +
    labs(x = x_label, y = expression(beta[1]), title = title) +
    theme_minimal()

  if (!is.null(bootstrap_result)) {
    p <- p + geom_ribbon(aes(ymin = lower, ymax = upper),
                         alpha = 0.2, fill = "blue")
  }

  return(p)
}

##################################################
##  ADVANCED FUNCTIONS
##################################################

#' Rolling Window QQ Regression
#'
#' @param y Dependent variable
#' @param x Independent variable
#' @param window_size Rolling window size
#' @param tau_y Y quantiles
#' @param tau_x X quantiles
#' @param parallel Use parallel processing
#'
#' @return List of QQ regression results for each window
#'
qq_rolling <- function(y, x,
                       window_size = 100,
                       tau_y = seq(0.1, 0.9, by = 0.1),
                       tau_x = seq(0.1, 0.9, by = 0.1),
                       bandwidth = 0.05,
                       parallel = TRUE) {

  n <- length(y)
  n_windows <- n - window_size + 1

  if (n_windows < 1) {
    stop("Window size is larger than data length")
  }

  cat("Running rolling QQ regression with", n_windows, "windows...\n")

  results <- list()

  for (w in 1:n_windows) {
    if (w %% 50 == 0) cat("Window:", w, "of", n_windows, "\n")

    idx <- w:(w + window_size - 1)
    y_win <- y[idx]
    x_win <- x[idx]

    results[[w]] <- qq_regression(y_win, x_win,
                                  tau_y = tau_y,
                                  tau_x = tau_x,
                                  bandwidth = bandwidth,
                                  parallel = parallel)
    results[[w]]$window_start <- w
    results[[w]]$window_end <- w + window_size - 1
  }

  return(results)
}

#' Extract Time-Varying Coefficients from Rolling QQ
#'
#' @param rolling_result Result from qq_rolling()
#' @param tau_y_target Target Y quantile
#' @param tau_x_target Target X quantile
#'
#' @return Data frame with time-varying coefficients
#'
extract_rolling_coef <- function(rolling_result,
                                 tau_y_target = 0.5,
                                 tau_x_target = 0.5) {

  n_windows <- length(rolling_result)

  # Find indices
  idx_y <- which.min(abs(rolling_result[[1]]$tau_y - tau_y_target))
  idx_x <- which.min(abs(rolling_result[[1]]$tau_x - tau_x_target))

  df <- data.frame(
    window = 1:n_windows,
    window_end = sapply(rolling_result, function(r) r$window_end),
    beta0 = sapply(rolling_result, function(r) r$beta0[idx_y, idx_x]),
    beta1 = sapply(rolling_result, function(r) r$beta1[idx_y, idx_x])
  )

  return(df)
}

#' Multivariate QQ Regression
#'
#' @param y Dependent variable
#' @param X Matrix of independent variables
#' @param tau_y Y quantiles
#' @param tau_x X quantiles (for each independent variable)
#' @param bandwidth Bandwidth
#'
#' @return List of QQ regression results for each independent variable
#'
qq_multivariate <- function(y, X,
                            tau_y = seq(0.1, 0.9, by = 0.1),
                            tau_x = seq(0.1, 0.9, by = 0.1),
                            bandwidth = 0.05) {

  if (!is.matrix(X)) X <- as.matrix(X)

  n_vars <- ncol(X)
  var_names <- if (!is.null(colnames(X))) colnames(X) else paste0("X", 1:n_vars)

  results <- list()

  for (v in 1:n_vars) {
    cat("Processing variable:", var_names[v], "\n")
    results[[var_names[v]]] <- qq_regression(y, X[, v],
                                              tau_y = tau_y,
                                              tau_x = tau_x,
                                              bandwidth = bandwidth)
  }

  return(results)
}

##################################################
##  SUMMARY AND TESTING FUNCTIONS
##################################################

#' Summary statistics for QQ Regression
#'
#' @param qq_result Result from qq_regression()
#'
#' @return Prints summary and returns key statistics
#'
summary_qq <- function(qq_result) {

  cat("\n=== Quantile-on-Quantile Regression Summary ===\n\n")

  cat("Data:\n")
  cat("  Sample size:", length(qq_result$y), "\n")
  cat("  Y quantiles:", length(qq_result$tau_y),
      "(", min(qq_result$tau_y), "to", max(qq_result$tau_y), ")\n")
  cat("  X quantiles:", length(qq_result$tau_x),
      "(", min(qq_result$tau_x), "to", max(qq_result$tau_x), ")\n")
  cat("  Bandwidth:", qq_result$bandwidth, "\n")
  cat("  Method:", qq_result$method, "\n\n")

  cat("Beta1 (Slope) Statistics:\n")
  cat("  Min:", round(min(qq_result$beta1, na.rm = TRUE), 4), "\n")
  cat("  Max:", round(max(qq_result$beta1, na.rm = TRUE), 4), "\n")
  cat("  Mean:", round(mean(qq_result$beta1, na.rm = TRUE), 4), "\n")
  cat("  Median:", round(median(qq_result$beta1, na.rm = TRUE), 4), "\n")
  cat("  Std Dev:", round(sd(as.vector(qq_result$beta1), na.rm = TRUE), 4), "\n\n")

  # Identify extreme regions
  extreme_high <- which(qq_result$beta1 == max(qq_result$beta1, na.rm = TRUE),
                        arr.ind = TRUE)
  extreme_low <- which(qq_result$beta1 == min(qq_result$beta1, na.rm = TRUE),
                       arr.ind = TRUE)

  cat("Extreme Values:\n")
  cat("  Highest beta1 at tau_y =", qq_result$tau_y[extreme_high[1, 1]],
      ", tau_x =", qq_result$tau_x[extreme_high[1, 2]], "\n")
  cat("  Lowest beta1 at tau_y =", qq_result$tau_y[extreme_low[1, 1]],
      ", tau_x =", qq_result$tau_x[extreme_low[1, 2]], "\n")

  # Return invisibly
  invisible(list(
    beta1_min = min(qq_result$beta1, na.rm = TRUE),
    beta1_max = max(qq_result$beta1, na.rm = TRUE),
    beta1_mean = mean(qq_result$beta1, na.rm = TRUE),
    beta1_sd = sd(as.vector(qq_result$beta1), na.rm = TRUE)
  ))
}

##################################################
##  EXAMPLE USAGE
##################################################

run_example <- function() {

  cat("\n========================================\n")
  cat("   Quantile-on-Quantile Regression\n")
  cat("           Example Analysis\n")
  cat("========================================\n\n")

  # Generate example data
  set.seed(42)
  n <- 500

  # Generate data with heterogeneous dependence
  x <- rnorm(n)

  # Y depends on X differently at different quantiles
  # Lower quantiles: stronger dependence
  # Upper quantiles: weaker dependence
  epsilon <- rnorm(n)
  y <- 0.5 * x + 0.3 * x * (x < quantile(x, 0.25)) +
       0.8 * x * (x > quantile(x, 0.75)) +
       (1 + 0.5 * abs(x)) * epsilon

  cat("Generated synthetic data with n =", n, "\n")
  cat("Data has heterogeneous dependence structure\n\n")

  # Run QQ regression
  cat("Running QQ Regression...\n")
  system.time({
    qq_result <- qq_regression(
      y = y,
      x = x,
      tau_y = seq(0.1, 0.9, by = 0.1),
      tau_x = seq(0.1, 0.9, by = 0.1),
      bandwidth = 0.05,
      method = "local_linear",
      parallel = TRUE
    )
  })

  # Summary
  summary_qq(qq_result)

  # Visualizations
  cat("\nCreating visualizations...\n")

  # 1. Heatmap
  p1 <- plot_qq_heatmap(qq_result, coef = "beta1",
                         title = "QQ Regression: Beta1 Coefficients")
  print(p1)

  # 2. Contour plot
  p2 <- plot_qq_contour(qq_result, coef = "beta1",
                         title = "QQ Regression: Contour Plot")
  print(p2)

  # 3. Slice plots
  p3 <- plot_qq_slice(qq_result, fixed_quantile = "x", fixed_value = 0.5)
  p4 <- plot_qq_slice(qq_result, fixed_quantile = "y", fixed_value = 0.5)
  gridExtra::grid.arrange(p3, p4, ncol = 2)

  # 4. 3D surface (if interactive)
  if (interactive()) {
    fig <- plot_qq_3d(qq_result, coef = "beta1",
                      title = "3D QQ Regression Surface")
    print(fig)
  }

  cat("\nExample completed!\n")

  return(qq_result)
}

# Run example if script is sourced directly
if (interactive()) {
  cat("\nTo run the example, call: run_example()\n")
  cat("To use with your data:\n")
  cat("  result <- qq_regression(y = your_y, x = your_x)\n")
  cat("  summary_qq(result)\n")
  cat("  plot_qq_heatmap(result)\n")
}
