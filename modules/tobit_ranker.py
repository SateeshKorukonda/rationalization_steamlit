import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression


def _safe_logcdf(z):
    return stats.norm.logcdf(z)


def _safe_logpdf(z):
    return stats.norm.logpdf(z)


def tobit_neg_loglik_with_ridge(params, X, y, l2=1e-3):
    """
    Negative log-likelihood for Tobit model with L2 regularization
    """
    n_features = X.shape[1]
    beta = params[:n_features]
    log_sigma = params[n_features]
    sigma = np.exp(log_sigma) + 1e-12
    
    mu = X @ beta
    censored = (y <= 0)
    uncensored = (y > 0)
    
    nll = 0.0
    
    if censored.any():
        z = (-mu[censored]) / sigma
        nll -= np.sum(_safe_logcdf(z))
    
    if uncensored.any():
        z = (y[uncensored] - mu[uncensored]) / sigma
        nll -= np.sum(_safe_logpdf(z) - np.log(sigma))
    
    nll += 0.5 * l2 * np.sum(beta**2)
    
    return nll


def fit_tobit_stable(X, y, l2=1e-3, max_iter=500):
    """
    Fit Tobit model 
    """
    eps = 1e-8
    scale = np.std(y) if np.std(y) > eps else 1.0
    y_scaled = y / scale
    
    n_features = X.shape[1]
    positive_mask = (y_scaled > 0)
    
    if positive_mask.sum() > n_features:
        try:
            beta_init = np.linalg.lstsq(X[positive_mask], y_scaled[positive_mask], rcond=None)[0]
            residuals = y_scaled[positive_mask] - X[positive_mask] @ beta_init
            sigma_init = np.std(residuals) if np.std(residuals) > 1e-6 else 0.25
        except Exception:
            beta_init = np.zeros(n_features)
            sigma_init = 0.5
    else:
        beta_init = np.zeros(n_features)
        sigma_init = 0.5
    
    x0 = np.concatenate([beta_init, [np.log(sigma_init)]])
    
    try:
        result = minimize(
            tobit_neg_loglik_with_ridge,
            x0,
            args=(X, y_scaled, l2),
            method="L-BFGS-B",
            options={"maxiter": max_iter, "ftol": 1e-8, "gtol": 1e-6}
        )
        
        success = bool(result.success) and result.nit > 2 and np.isfinite(result.fun)
        
        output = {
            "success": success,
            "nit": int(result.nit),
            "fun": float(result.fun) if np.isfinite(result.fun) else np.inf,
            "scale": scale
        }
        
        if success:
            output["beta"] = result.x[:n_features]
            output["sigma"] = np.exp(result.x[n_features]) * scale
        else:
            output["beta"] = None
            output["sigma"] = None
            
    except Exception as e:
        print(f"  Tobit optimization error: {e}")
        output = {
            "success": False,
            "beta": None,
            "sigma": None,
            "scale": scale
        }
    
    return output


def tobit_predict_scores(beta, sigma, X):
    """
    Predict scores using fitted Tobit model
    """
    mu = X @ beta
    denom = (sigma + 1e-12)
    
    # Probability of positive contribution
    prob_positive = stats.norm.cdf(mu / denom)
    
    # Mills ratio for expected value
    phi = stats.norm.pdf(mu / denom)
    Phi = np.clip(prob_positive, 1e-12, 1 - 1e-12)
    mills_ratio = phi / Phi
    
    # Expected value conditional on being positive
    expected_conditional = mu + denom * mills_ratio
    
    # Unconditional expected value
    expected_unconditional = prob_positive * expected_conditional
    
    return {
        "latent_score": mu,
        "prob_positive": prob_positive,
        "expected_conditional": expected_conditional,
        "expected_unconditional": expected_unconditional
    }


def fit_hurdle_model(X, y):
    """
    Hurdle model: Two-part model
    Part 1: Logistic regression for probability of positive
    Part 2: Linear regression for amount if positive
    
    Returns fitted models and scaler
    """
    print("  Training hurdle model (Logistic + Linear)")
    
    # Part 1: Logistic regression for probability of positive
    y_binary = (y > 0).astype(int)
    
    try:
        logistic_model = LogisticRegression(max_iter=1000, random_state=42)
        logistic_model.fit(X, y_binary)
        print("    Logistic model fitted")
    except Exception as e:
        print(f"    Logistic regression failed: {e}")
        logistic_model = None
    
    # Part 2: Linear regression for positive amounts
    positive_mask = (y > 0)
    linear_model = None
    
    if positive_mask.sum() >= 5:
        try:
            linear_model = LinearRegression()
            linear_model.fit(X[positive_mask], y[positive_mask])
            print("    Linear model fitted")
        except Exception as e:
            print(f"    Linear regression failed: {e}")
            linear_model = None
    else:
        print(f"    Insufficient positive samples ({positive_mask.sum()})")
    
    return {
        'logistic_model': logistic_model,
        'linear_model': linear_model,
        'positive_mean': y[positive_mask].mean() if positive_mask.any() else 0.0,
        'overall_mean': y_binary.mean()
    }


def hurdle_predict_scores(hurdle_model, X):
    """
    Predict scores using hurdle model
    """
    logistic_model = hurdle_model['logistic_model']
    linear_model = hurdle_model['linear_model']
    
    # Part 1: Probability of positive
    if logistic_model is not None:
        prob_positive = logistic_model.predict_proba(X)[:, 1]
    else:
        prob_positive = np.full(len(X), hurdle_model['overall_mean'])
    
    # Part 2: Expected amount if positive
    if linear_model is not None:
        intensity = np.maximum(linear_model.predict(X), 0.0)
    else:
        intensity = np.full(len(X), hurdle_model['positive_mean'])
    
    # Expected unconditional value
    expected_unconditional = prob_positive * intensity
    
    return prob_positive  # Return prob_positive as the ranking score


def train_tobit_ranker(feature_df, target):
    print("\nTraining Tobit Ranker")
    print("="*50)
    
    # Select only numeric features
    X = feature_df.select_dtypes(include=[np.number]).fillna(0.0).values
    y = target.values
    
    print(f"  Training data shape: {X.shape}")
    print(f"  Target stats: mean={y.mean():.6f}, std={y.std():.6f}, zeros={np.sum(y==0)}")
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Try Tobit fit first
    print("\n  Attempting Tobit model fit...")
    tobit_fit_result = fit_tobit_stable(X_scaled, y, l2=1e-3, max_iter=500)
    
    if tobit_fit_result['success']:
        # Tobit succeeded
        beta = tobit_fit_result['beta']
        sigma = tobit_fit_result['sigma']
        
        predictions = tobit_predict_scores(beta, sigma, X_scaled)
        scores = predictions['prob_positive']
        
        print(f"  Tobit fit SUCCESSFUL")
        print(f"  Iterations: {tobit_fit_result['nit']}")
        print(f"  Sigma: {sigma:.6f}")
        print(f"  Score range: [{scores.min():.4f}, {scores.max():.4f}]")
        print(f"  Score mean: {scores.mean():.4f}")
        
        return {
            'model': {
                'type': 'tobit',
                'beta': beta,
                'sigma': sigma,
                'scaler': scaler
            },
            'scores': scores,
            'success': True,
            'method': 'tobit'
        }
    
    else:
        # Tobit failed, use hurdle fallback
        print(f"  Tobit fit FAILED")
        print(f"\n  Falling back to Hurdle model...")
        
        hurdle_model = fit_hurdle_model(X_scaled, y)
        scores = hurdle_predict_scores(hurdle_model, X_scaled)
        
        print(f"  Hurdle model APPLIED")
        print(f"    Score range: [{scores.min():.4f}, {scores.max():.4f}]")
        print(f"    Score mean: {scores.mean():.4f}")
        
        return {
            'model': {
                'type': 'hurdle',
                'logistic_model': hurdle_model['logistic_model'],
                'linear_model': hurdle_model['linear_model'],
                'positive_mean': hurdle_model['positive_mean'],
                'overall_mean': hurdle_model['overall_mean'],
                'scaler': scaler
            },
            'scores': scores,
            'success': False,  # False because Tobit failed
            'method': 'hurdle'
        }


def predict_tobit_scores(tobit_artifacts, X):
    if isinstance(X, pd.DataFrame):
        X = X.values
    
    model = tobit_artifacts['model']
    scaler = model['scaler']
    model_type = model['type']
    
    # Standardize features
    X_scaled = scaler.transform(X)
    
    if model_type == 'tobit':
        # Use Tobit predictions
        beta = model['beta']
        sigma = model['sigma']
        predictions = tobit_predict_scores(beta, sigma, X_scaled)
        return predictions['prob_positive']
    
    elif model_type == 'hurdle':
        # Use Hurdle predictions
        hurdle_model = {
            'logistic_model': model['logistic_model'],
            'linear_model': model['linear_model'],
            'positive_mean': model['positive_mean'],
            'overall_mean': model['overall_mean']
        }
        return hurdle_predict_scores(hurdle_model, X_scaled)
    
    else:
        raise ValueError(f"Unknown model type: {model_type}")