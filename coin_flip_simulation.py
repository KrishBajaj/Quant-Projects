import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
import pymc as pm

np.random.seed(42)

n_flips = 10000
flips = np.random.binomial(1, 0.5, n_flips)
num_heads = np.sum(flips)

plt.hist(flips, bins=2, edgecolor='black', alpha=0.7)
plt.xticks([0, 1], ['Tails', 'Heads'])
plt.title('Distribution of Coin Flip Outcomes')
plt.ylabel('Frequency')
plt.show()

p_hat = np.mean(flips)
n = len(flips)
conf_level = 0.95
z_score = stats.norm.ppf(1 - (1 - conf_level) / 2)
margin_error = z_score * np.sqrt(p_hat * (1 - p_hat) / n)
ci_lower = p_hat - margin_error
ci_upper = p_hat + margin_error

print(f"Estimated p: {p_hat:.3f}")
print(f"{int(conf_level*100)}% CI for p: ({ci_lower:.3f}, {ci_upper:.3f})")

test_stat = (p_hat - 0.5) / np.sqrt(p_hat * (1 - p_hat) / n)
p_value = 2 * (1 - stats.norm.cdf(abs(test_stat)))
print(f"p-value for testing p=0.5: {p_value:.4f}")

with pm.Model() as model:
    p = pm.Beta('p', alpha=2, beta=2)
    obs = pm.Bernoulli('obs', p=p, observed=flips)
    trace = pm.sample(2000, tune=1000, cores=2, return_inferencedata=False)

import arviz as az
az.summary(trace)

posterior_mean = np.mean(trace['p'])
credible_interval = np.percentile(trace['p'], [2.5, 97.5])
print(f"Posterior mean of p: {posterior_mean:.3f}")
print(f"95% credible interval: ({credible_interval[0]:.3f}, {credible_interval[1]:.3f})")

k = 5200
simulation_runs = 10000
simulated_heads = np.random.binomial(n, p_hat, simulation_runs)
prob_more_than_k = np.mean(simulated_heads > k)

print(f"Estimated probability of > {k} heads (from simulation): {prob_more_than_k:.4f}")

mean = n * p_hat
std_dev = np.sqrt(n * p_hat * (1 - p_hat))
z = (k + 0.5 - mean) / std_dev
analytical_prob = 1 - stats.norm.cdf(z)
print(f"Analytical tail probability (CLT): {analytical_prob:.4f}")