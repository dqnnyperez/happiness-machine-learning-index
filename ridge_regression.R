# Team 49 - Happiness Machine Learning Index
# Ridge Regression (L2 Regularization) for Happiness Score Prediction

suppressPackageStartupMessages({
  if (!requireNamespace("glmnet", quietly = TRUE)) {
    stop("Package 'glmnet' is required. Please install it using install.packages('glmnet').")
  }
  library(glmnet)
})

# Load dataset
data_file <- "2019.csv"
if (!file.exists(data_file)) {
  stop(paste("Dataset", data_file, "not found in current working directory."))
}

happiness_data <- read.csv(data_file)

# Prepare predictors and target variable
predictor_cols <- c(
  "GDP.per.capita",
  "Social.support",
  "Healthy.life.expectancy",
  "Freedom.to.make.life.choices",
  "Generosity",
  "Perceptions.of.corruption"
)

X <- as.matrix(happiness_data[, predictor_cols])
y <- happiness_data$Score

# Set seed for reproducible cross-validation fold splits
set.seed(42)

# Perform 10-fold cross-validation to select optimal L2 penalty parameter (lambda)
cv_ridge <- cv.glmnet(X, y, alpha = 0, standardize = TRUE)
best_lambda <- cv_ridge$lambda.min

# Fit final Ridge model using optimal lambda
ridge_model <- glmnet(X, y, alpha = 0, lambda = best_lambda, standardize = TRUE)

# Calculate in-sample predictions and evaluation metrics
y_pred <- as.vector(predict(ridge_model, s = best_lambda, newx = X))
residuals <- y - y_pred
rss <- sum(residuals^2)
tss <- sum((y - mean(y))^2)
r_squared <- 1 - (rss / tss)
rmse <- sqrt(mean(residuals^2))

# Display model summary
cat("========================================================\n")
cat("Team 49: Ridge Regression (alpha = 0, L2 Regularization)\n")
cat("========================================================\n")
cat(sprintf("Optimal Lambda (lambda.min): %.5f\n", best_lambda))
cat(sprintf("In-Sample R-squared:         %.4f\n", r_squared))
cat(sprintf("Root Mean Squared Error:     %.4f\n", rmse))
cat("--------------------------------------------------------\n")
cat("Model Coefficients:\n")
print(coef(ridge_model))
cat("========================================================\n")
