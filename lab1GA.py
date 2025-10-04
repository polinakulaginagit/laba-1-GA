import os
import math
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Tuple, List, Optional


np.random.seed(42) 

FIGDIR = "figs"
os.makedirs(FIGDIR, exist_ok=True)

# Настройки для оформления графиков
plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 140,
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
})

class GASettings:
    def __init__(
        self,
        pop_size: int = 100,
        k_tournament: int = 3,      
        p_mut: float = 0.02,        
        p_cx: float = 0.6,          
        cx_type: str = "uniform",   
        sigma_mut: float = 0.15,    
        generations: int = 140,    
        gap: float = 0.5,           
        elite: int = 1,             
    ):
        self.pop_size = pop_size
        self.k_tournament = k_tournament
        self.p_mut = p_mut
        self.p_cx = p_cx
        self.cx_type = cx_type
        self.sigma_mut = sigma_mut
        self.generations = generations
        self.gap = gap
        self.elite = elite


def _fitness(values: np.ndarray, x_real: float) -> float:
    idx = int(round(x_real))
    if idx < 0: idx = 0
    if idx >= len(values): idx = len(values) - 1
    return values[idx]


def _tournament_select(values: np.ndarray, pop: np.ndarray, k: int) -> float:
    n = len(pop)
    inds = np.random.randint(0, n, size=k)
    cand = pop[inds]
    fits = np.array([_fitness(values, x) for x in cand])
    return cand[np.argmax(fits)]


def _crossover(a: float, b: float, p_cx: float, cx_type: str, lo: float, hi: float) -> float:
    if np.random.rand() > p_cx:
        return a if np.random.rand() < 0.5 else b
    if cx_type == "blend":
        low, high = (a, b) if a <= b else (b, a)
        alpha = 0.5
        rng_lo = low - alpha * (high - low)
        rng_hi = high + alpha * (high - low)
        child = np.random.uniform(rng_lo, rng_hi)
    else:  
        w = np.random.rand()
        child = w * a + (1 - w) * b
    return float(np.clip(child, lo, hi))


def _mutate(x: float, p_mut: float, sigma: float, lo: float, hi: float) -> float:
    if np.random.rand() < p_mut:
        step = np.random.normal(0.0, sigma) * (hi - lo)
        x = x + step
    return float(np.clip(x, lo, hi))


def run_ga_once(values: np.ndarray, settings: GASettings, rng: Optional[np.random.Generator] = None) -> Dict:
    if rng is None:
        rng = np.random.default_rng()

    N = len(values)
    lo, hi = 0.0, float(N - 1)

    pop = rng.uniform(lo, hi, size=settings.pop_size)

    argmax = int(np.argmax(values))
    real_max = values[argmax]

    best_overall = -np.inf
    best_idx = None
    t_hit: Optional[int] = None

    replace_num = max(settings.elite, int(settings.pop_size * settings.gap))
    replace_num = min(replace_num, settings.pop_size)

    for gen in range(1, settings.generations + 1):
        fits = np.array([_fitness(values, x) for x in pop])
        order = np.argsort(-fits)
        pop = pop[order]
        fits = fits[order]

        next_pop = [pop[i] for i in range(settings.elite)]

        if fits[0] > best_overall:
            best_overall = fits[0]
            best_idx = int(round(pop[0]))
            if best_idx == argmax and t_hit is None:
                t_hit = gen

        while len(next_pop) < replace_num:
            pa = _tournament_select(values, pop, settings.k_tournament)
            pb = _tournament_select(values, pop, settings.k_tournament)
            child = _crossover(pa, pb, settings.p_cx, settings.cx_type, lo, hi)
            child = _mutate(child, settings.p_mut, settings.sigma_mut, lo, hi)
            next_pop.append(child)

        while len(next_pop) < settings.pop_size:
            next_pop.append(pop[len(next_pop) % len(pop)])

        pop = np.array(next_pop, dtype=float)

    fits = np.array([_fitness(values, x) for x in pop])
    top = np.argmax(fits)
    best_idx = int(round(pop[top]))
    best_val = fits[top]
    regret = float(real_max - best_val)

    return {
        "best_idx": best_idx,
        "best_val": best_val,
        "argmax": argmax,
        "real_max": float(real_max),
        "regret": regret,
        "t_hit": t_hit,  
    }

#метрики

def aggregate_runs(runs: List[Dict]) -> Tuple[float, float, Optional[float]]:
    hits = np.array([1 if r["best_idx"] == r["argmax"] else 0 for r in runs], dtype=int)
    hit_rate = float(hits.mean())

    regrets = np.array([r["regret"] for r in runs], dtype=float)
    median_regret = float(np.median(regrets))

    t_hits = [r["t_hit"] for r in runs if r["t_hit"] is not None]
    median_t_hit = float(np.median(t_hits)) if len(t_hits) > 0 else None
    return hit_rate, median_regret, median_t_hit

def make_values(dist: str, N: int = 5000, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if dist == "uniform":
        vals = rng.uniform(0, 100, size=N)
    elif dist == "normal":
        vals = np.clip(rng.normal(loc=50.0, scale=15.0, size=N), 0, 100)
    elif dist == "exponential":
        # распределение с редкими крупными значениями
        vals = rng.exponential(scale=15.0, size=N)
        vals = np.clip(vals, 0, 100)
    else:
        raise ValueError("Unknown dist")
    return vals.astype(float)

#графики

def saveplot(fname: str, tight: bool = True) -> None:
    path = os.path.join(FIGDIR, fname)
    if tight:
        plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def plot_1d(xs, ys, title, xlabel, ylabel, fname):
    plt.figure(figsize=(6,4))
    plt.plot(xs, ys, marker="o")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(alpha=0.3)
    saveplot(fname)


def plot_heat(X, Y, Z, title, xlabel, ylabel, cbarlabel, fname):
    plt.figure(figsize=(6,4.6))
    im = plt.imshow(Z, origin="lower", aspect="auto",
                    extent=[X.min(), X.max(), Y.min(), Y.max()],
                    cmap="viridis")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    cbar = plt.colorbar(im)
    cbar.set_label(cbarlabel)
    saveplot(fname)

#серия экспериментов #1 - равномерное распределение

def experiment_uniform():
    values = make_values("uniform", N=5000, seed=1)

    RUNS = 30
    base = GASettings(pop_size=100, k_tournament=3, p_mut=0.02,
                      p_cx=0.6, cx_type="uniform", generations=140, gap=0.5)

    ks = np.array([2,3,5])
    pmuts = np.array([0.01, 0.02, 0.05])

    hit, reg, th = [], [], []
    for k in ks:
        base.k_tournament = int(k)
        runs = [run_ga_once(values, base) for _ in range(RUNS)]
        h, r, t = aggregate_runs(runs)
        hit.append(h); reg.append(r); th.append(t or np.nan)

    plot_1d(ks, hit, "Uniform: Hit rate vs k (p_mut=0.02)",
            "tournament k", "hit rate", "U_hit_vs_k.png")
    plot_1d(ks, reg, "Uniform: Median regret vs k (p_mut=0.02)",
            "tournament k", "median regret", "U_regret_vs_k.png")
    plot_1d(ks, th, "Uniform: Median T_hit vs k (p_mut=0.02)",
            "tournament k", "median T_hit (gen)", "U_Thit_vs_k.png")

    base.k_tournament = 3
    hit, reg, th = [], [], []
    for pm in pmuts:
        base.p_mut = float(pm)
        runs = [run_ga_once(values, base) for _ in range(RUNS)]
        h, r, t = aggregate_runs(runs)
        hit.append(h); reg.append(r); th.append(t or np.nan)

    plot_1d(pmuts, hit, "Uniform: Hit rate vs p_mut (k=3)",
            "p_mut", "hit rate", "U_hit_vs_pmut.png")
    plot_1d(pmuts, reg, "Uniform: Median regret vs p_mut (k=3)",
            "p_mut", "median regret", "U_regret_vs_pmut.png")
    plot_1d(pmuts, th, "Uniform: Median T_hit vs p_mut (k=3)",
            "p_mut", "median T_hit (gen)", "U_Thit_vs_pmut.png")

    K, P = np.meshgrid(ks, pmuts)
    H = np.zeros_like(K, dtype=float)
    R = np.zeros_like(K, dtype=float)
    T = np.zeros_like(K, dtype=float)
    for i in range(P.shape[0]):
        for j in range(P.shape[1]):
            base.k_tournament = int(K[i,j])
            base.p_mut = float(P[i,j])
            runs = [run_ga_once(values, base) for _ in range(RUNS)]
            h, r, t = aggregate_runs(runs)
            H[i,j] = h
            R[i,j] = r
            T[i,j] = (t or np.nan)

    plot_heat(ks, pmuts, H, "Uniform: Hit rate (k × p_mut)",
              "tournament k", "p_mut", "hit rate", "U_heat_hit.png")
    plot_heat(ks, pmuts, R, "Uniform: Median regret (k × p_mut)",
              "tournament k", "p_mut", "median regret", "U_heat_regret.png")
    plot_heat(ks, pmuts, T, "Uniform: Median T_hit (k × p_mut)",
              "tournament k", "p_mut", "median T_hit (gen)", "U_heat_Thit.png")

#серия экспериментов #2 - нормальное распределение

def experiment_normal():

    print("[N] normal …")
    values = make_values("normal", N=5000, seed=2)

    RUNS = 30
    base = GASettings(pop_size=100, k_tournament=3, p_mut=0.02,
                      p_cx=0.6, cx_type="uniform", generations=140, gap=0.5)

    ks = np.array([2,3,5])
    pmuts = np.array([0.01, 0.02, 0.05])

    hit, reg, th = [], [], []
    for k in ks:
        base.k_tournament = int(k)
        runs = [run_ga_once(values, base) for _ in range(RUNS)]
        h, r, t = aggregate_runs(runs)
        hit.append(h); reg.append(r); th.append(t or np.nan)

    plot_1d(ks, hit, "Normal: Hit rate vs k (p_mut=0.02)",
            "tournament k", "hit rate", "N_hit_vs_k.png")
    plot_1d(ks, reg, "Normal: Median regret vs k (p_mut=0.02)",
            "tournament k", "median regret", "N_regret_vs_k.png")
    plot_1d(ks, th, "Normal: Median T_hit vs k (p_mut=0.02)",
            "tournament k", "median T_hit (gen)", "N_Thit_vs_k.png")

    base.k_tournament = 3
    hit, reg, th = [], [], []
    for pm in pmuts:
        base.p_mut = float(pm)
        runs = [run_ga_once(values, base) for _ in range(RUNS)]
        h, r, t = aggregate_runs(runs)
        hit.append(h); reg.append(r); th.append(t or np.nan)

    plot_1d(pmuts, hit, "Normal: Hit rate vs p_mut (k=3)",
            "p_mut", "hit rate", "N_hit_vs_pmut.png")
    plot_1d(pmuts, reg, "Normal: Median regret vs p_mut (k=3)",
            "p_mut", "median regret", "N_regret_vs_pmut.png")
    plot_1d(pmuts, th, "Normal: Median T_hit vs p_mut (k=3)",
            "p_mut", "median T_hit (gen)", "N_Thit_vs_pmut.png")

    # теплокарты
    K, P = np.meshgrid(ks, pmuts)
    H = np.zeros_like(K, dtype=float)
    R = np.zeros_like(K, dtype=float)
    T = np.zeros_like(K, dtype=float)
    for i in range(P.shape[0]):
        for j in range(P.shape[1]):
            base.k_tournament = int(K[i,j])
            base.p_mut = float(P[i,j])
            runs = [run_ga_once(values, base) for _ in range(RUNS)]
            h, r, t = aggregate_runs(runs)
            H[i,j] = h
            R[i,j] = r
            T[i,j] = (t or np.nan)

    plot_heat(ks, pmuts, H, "Normal: Hit rate (k × p_mut)",
              "tournament k", "p_mut", "hit rate", "N_heat_hit.png")
    plot_heat(ks, pmuts, R, "Normal: Median regret (k × p_mut)",
              "tournament k", "p_mut", "median regret", "N_heat_regret.png")
    plot_heat(ks, pmuts, T, "Normal: Median T_hit (k × p_mut)",
              "tournament k", "p_mut", "median T_hit (gen)", "N_heat_Thit.png")


#серия экспериментов #3 - экспоненциальное распределение
def experiment_exponential():

    print("[E] exponential …")
    values = make_values("exponential", N=5000, seed=3)

    RUNS = 30
    base = GASettings(pop_size=100, k_tournament=3, p_mut=0.02,
                      p_cx=0.6, cx_type="uniform", generations=140, gap=0.5)

    ks = np.array([2,3,5])
    pmuts = np.array([0.01, 0.02, 0.05])

    # теплокарта 
    K, P = np.meshgrid(ks, pmuts)
    H = np.zeros_like(K, dtype=float)
    R = np.zeros_like(K, dtype=float)
    T = np.zeros_like(K, dtype=float)
    for i in range(P.shape[0]):
        for j in range(P.shape[1]):
            base.k_tournament = int(K[i,j])
            base.p_mut = float(P[i,j])
            runs = [run_ga_once(values, base) for _ in range(RUNS)]
            h, r, t = aggregate_runs(runs)
            H[i,j] = h
            R[i,j] = r
            T[i,j] = (t or np.nan)

    plot_heat(ks, pmuts, H, "Exponential: Hit rate (k × p_mut)",
              "tournament k", "p_mut", "hit rate", "E_heat_hit.png")
    plot_heat(ks, pmuts, R, "Exponential: Median regret (k × p_mut)",
              "tournament k", "p_mut", "median regret", "E_heat_regret.png")
    plot_heat(ks, pmuts, T, "Exponential: Median T_hit (k × p_mut)",
              "tournament k", "p_mut", "median T_hit (gen)", "E_heat_Thit.png")

    # Попробуем влияние размера популяции
    pop_sizes = np.array([50, 100, 300, 600])
    hit, reg = [], []
    for ps in pop_sizes:
        base.pop_size = int(ps)
        base.k_tournament = 3
        base.p_mut = 0.02
        runs = [run_ga_once(values, base) for _ in range(RUNS)]
        h, r, _ = aggregate_runs(runs)
        hit.append(h); reg.append(r)

    plot_1d(pop_sizes, hit, "Exponential: Hit rate vs population size",
            "population size", "hit rate", "E_popsize_hit.png")
    plot_1d(pop_sizes, reg, "Exponential: Median regret vs population size",
            "population size", "median regret", "E_popsize_regret.png")

    # Вероятность кроссинговера и тип
    cx_types = ["uniform", "blend"]
    p_cxs = np.array([0.2, 0.6, 1.0])
    Hcx = np.zeros((len(cx_types), len(p_cxs)))
    Rcx = np.zeros_like(Hcx)
    Tcx = np.zeros_like(Hcx)
    base.pop_size = 300 
    base.k_tournament = 3
    base.p_mut = 0.02

    for i, cxt in enumerate(cx_types):
        for j, pcx in enumerate(p_cxs):
            base.cx_type = cxt
            base.p_cx = float(pcx)
            runs = [run_ga_once(values, base) for _ in range(RUNS)]
            h, r, t = aggregate_runs(runs)
            Hcx[i,j] = h; Rcx[i,j] = r; Tcx[i,j] = (t or np.nan)

    plt.figure(figsize=(6,4.6))
    im = plt.imshow(Hcx, origin="lower", aspect="auto", cmap="viridis",
                    extent=[p_cxs.min(), p_cxs.max(), -0.5, len(cx_types)-0.5])
    plt.yticks(ticks=np.arange(len(cx_types)), labels=cx_types)
    plt.xlabel("p_cx")
    plt.ylabel("crossover type")
    plt.title("Exponential: hit rate (p_cx × crossover)")
    cbar = plt.colorbar(im); cbar.set_label("hit rate")
    saveplot("E_cx_hit.png")

    plt.figure(figsize=(6,4.6))
    im = plt.imshow(Rcx, origin="lower", aspect="auto", cmap="magma",
                    extent=[p_cxs.min(), p_cxs.max(), -0.5, len(cx_types)-0.5])
    plt.yticks(ticks=np.arange(len(cx_types)), labels=cx_types)
    plt.xlabel("p_cx")
    plt.ylabel("crossover type")
    plt.title("Exponential: median regret (p_cx × crossover)")
    cbar = plt.colorbar(im); cbar.set_label("median regret")
    saveplot("E_cx_regret.png")

    plt.figure(figsize=(6,4.6))
    im = plt.imshow(Tcx, origin="lower", aspect="auto", cmap="plasma",
                    extent=[p_cxs.min(), p_cxs.max(), -0.5, len(cx_types)-0.5])
    plt.yticks(ticks=np.arange(len(cx_types)), labels=cx_types)
    plt.xlabel("p_cx")
    plt.ylabel("crossover type")
    plt.title("Exponential: median T_hit (p_cx × crossover)")
    cbar = plt.colorbar(im); cbar.set_label("median T_hit (gen)")
    saveplot("E_cx_Thit.png")

    # Влияние количества поколений
    gens_list = np.array([80, 140, 240])
    hit, reg, th = [], [], []
    base.pop_size = 300
    base.k_tournament = 3
    base.p_mut = 0.02
    base.cx_type = "blend"
    base.p_cx = 1.0

    for g in gens_list:
        base.generations = int(g)
        runs = [run_ga_once(values, base) for _ in range(RUNS)]
        h, r, t = aggregate_runs(runs)
        hit.append(h); reg.append(r); th.append(t or np.nan)

    plot_1d(gens_list, hit, "Exponential: hit rate vs generations",
            "generations", "hit rate", "E_gens_hit.png")
    plot_1d(gens_list, reg, "Exponential: median regret vs generations",
            "generations", "median regret", "E_gens_regret.png")
    plot_1d(gens_list, th, "Exponential: median T_hit vs generations",
            "generations", "median T_hit (gen)", "E_gens_Thit.png")


if __name__ == "__main__":
    experiment_uniform()
    experiment_normal()
    experiment_exponential()
    print(f"Done. Figures in: {os.path.abspath(FIGDIR)}")

