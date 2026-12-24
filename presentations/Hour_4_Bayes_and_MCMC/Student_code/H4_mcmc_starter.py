"""MCMC starter: fit m = a + b log10(P) to 25 simulated Cepheids.   Run: python3 H4_mcmc_starter.py"""
# --- 1. Load the data
import numpy as np
import matplotlib.pyplot as plt

logP, m, err = np.loadtxt("H4_cepheids.txt", unpack=True)
print(len(m), "stars")

# --- 2. The model
def model(theta):
    a, b = theta
    return a + b*logP

# --- 3. The log-posterior
def log_post(theta):
    a, b = theta
    if not (10 < a < 20 and -10 < b < 10):   # priors
        return -np.inf
    chi2 = np.sum(((m - model(theta))/err)**2)
    return -0.5*chi2

# --- 4. The sampler
def metropolis(start, step, nsteps, rng):
    theta, lp = np.array(start), log_post(start)
    chain, accepted = [], 0
    for i in range(nsteps):
        new = theta + step*rng.normal(size=len(theta))
        lp_new = log_post(new)
        if np.log(rng.uniform()) < lp_new - lp:
            theta, lp = new, lp_new
            accepted += 1
        chain.append(theta)
    return np.array(chain), accepted/nsteps

# --- 5. Run and read the chain
starts = [(15.0, -1.5), (17.0, -5.5), (14.0, -5.0), (18.0, -2.0)]
step, nsteps, burn = np.array([0.08, 0.08]), 10000, 1000
rng, chains = np.random.default_rng(1), []
for start in starts:
    chain, acc = metropolis(start, step, nsteps, rng)
    chains.append(chain[burn:])
    print("accepted:", acc, " mean:", chain[burn:].mean(axis=0))
samples = np.vstack(chains)
for name, x in zip("ab", samples.T):
    print(name, np.percentile(x, [16, 50, 84]))

# --- 6. Look at it
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for chain in chains:
    ax[0].plot(chain[:, 1], lw=0.5)
ax[0].set(xlabel="step", ylabel="b")
ax[1].plot(samples[::10, 0], samples[::10, 1], ".", ms=2)
ax[1].set(xlabel="a", ylabel="b")
plt.show()
