# the-prisoner — Evolución de Agentes en el Dilema del Prisionero Iterado

Repositorio oficial del proyecto semestral de **TEL-351 · Agentes Inteligentes**, dedicado al modelado formal, planificación y **Aprendizaje por Refuerzo Online basado en Procesos de Decisión de Markov (MDP)** sobre el **Dilema del Prisionero Iterado (IPD)**.

El proyecto traza una progresión metodológica completa a través de **seis generaciones de agentes** —desde prototipos frecuentistas miopes y búsqueda en árboles *Expectimax* con clausura de Markov hasta aprendizaje en línea con factor de olvido exponencial (**Mitcha**) y exploración segura UCB (**Jacinto**)— junto con un **laboratorio web interactivo** desplegable vía Docker.

### Enlaces rápidos
- **Laboratorio web interactivo en vivo:** [https://ajta.tech/ipd/](https://ajta.tech/ipd/)
- **Informe técnico Taller V (Mitcha):** [`docs/taller5_mitcha.pdf`](docs/taller5_mitcha.pdf)
- **Referencia técnica Expectimax (Gary, $H = 2$):** [`docs/gary_expectimax.pdf`](docs/gary_expectimax.pdf)
- **Entregas de Talleres previos (I – IV):** [`docs/talleres_previos/`](docs/talleres_previos/)
- **Notebook reproducible (Colab / Jupyter):** [`notebooks/evolucion_agentes_taller5.ipynb`](notebooks/evolucion_agentes_taller5.ipynb)

---

## Resumen comparativo de generaciones

Resultados verificados sobre **10 semillas independientes (`seeds 0..9`, 200 rondas)** en el Primer Torneo de Axelrod (1980, 16 jugadores), el benchmark de Harper et al. (2017, 37 jugadores) y el Mega-Torneo general de la librería `axelrod` (171 estrategias):

| Etapa | Agente (`ipd/agents.py`) | Paradigma de decisión | Axelrod 1980 (10 seeds) | Harper 2017 (37 jug.) | Mega-Torneo (171 jug.) | Rasgo clave |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **I** | `CloudMiope` (*Cloud*) | Frecuentista miope ($\gamma = 0$) | `#11/16` (`1.939 ± 0.012`) | `#26/37` (`2.124`) | `#153/171` (`1.884`) | Maximiza pago inmediato; colapsa al equilibrio de Nash $(D, D)$. |
| **II** | `RulitoBellman` (*Rulito*) | Lookahead 1-paso ($\gamma = 0.90$), $P(O_t \mid s_{t-1})$ | `#6/16` (`2.473 ± 0.015`) | `#22/37` (`2.434`) | `#115/171` (`2.368`) | Incorpora descuento futuro, pero no condiciona la transición en $A_t$. |
| **III** | `ExpectimaxMarkovAgent` (*Gary*) | Árbol Expectimax ($H=2$) + hojas Markov TFT | **`#1/16`** (`2.692 ± 0.065`, 90% #1) | **`#3/37`** (`2.854`) | **`#8/171`** (`2.877`) | Referencia de búsqueda explícita (16 hojas) con cierre estacionario. |
| **IV** | `EmpiricalPolicyAgent` (*Base CDDC*) | MDP $8\times 4$ fijo offline ($T_0$ + Bellman) | `#4/16` (`2.544 ± 0.017`) | `#20/37` (`2.579`) | `#99/171` (`2.576`) | Emerge *Win-Stay, Lose-Shift* ($\pi_0 = \mathrm{CDDC}$), vulnerable a `Defector`. |
| **V** | `ForgettingTransitionRLAgent` (*Mitcha*) | **RL Online MDP $8\times 4$ con olvido** ($n_0=2, \lambda=0.90$) | **`#1/16`** (`2.650 ± 0.018`, **100% #1**) | `#15/37` (`2.685`) | `#21/171` (`2.795`) | **+78 puestos** sobre Base CDDC; plasticidad permanente ($\eta_k \ge 0.10$). |
| **VI** | `SafeUCBForgettingRLAgent` (*Jacinto*) | RL con olvido + compuerta *Safe UCB* ($c=1.5$) | **`#1/16`** (protege `CC`) | Top mitad | Top quintil | Explora estados sub-visitados sin romper cooperación mutua en `CC`. |

---

## Organización del repositorio

Todo el código de dominio vive en el paquete **`ipd/`** como **única fuente de verdad** (sin duplicación entre los scripts experimentales, las pruebas y el servidor web):

```text
the-prisoner/
├── ipd/                                   # Paquete central del dominio (fuente única de verdad)
│   ├── __init__.py                        # API pública unificada del paquete
│   ├── mdp.py                             # Estados memory-1, matriz 8x4, tabla empírica T_0 y solver Bellman
│   ├── agents.py                          # Las 6 generaciones: Cloud, Rulito, Gary, Base CDDC, Mitcha y Jacinto
│   └── rivals.py                          # Rivales sintéticos no estacionarios (CooperateThenDefect, ThreePhaseRival)
│
├── taller5_web/                           # Laboratorio web interactivo (HTTP server + visualizador MDP/Expectimax/Voxel)
│   ├── server.py                          # Servidor HTTP multihilo sin dependencias pesadas de framework
│   ├── run_web.sh                         # Script de arranque local rápido
│   ├── core/
│   │   ├── engine.py                      # Motor de simulaciones en vivo, torneos asíncronos y ejecutor aislado
│   │   ├── generations.py                 # Constructores de estrategias de usuario y sandbox AST seguro
│   │   └── session_store.py               # Aislamiento de sesiones por cliente
│   ├── data/                              # Cachés precalculados para carga instantánea (freq_cache, ring_cache)
│   └── static/                            # Interfaz web (HTML, CSS, JS, gráficos interactivos, arena 3D voxel, KaTeX)
│
├── experiments/                           # Scripts reproducibles de generación de partidas, torneos y gráficas
│   ├── run_experiment.py                  # Tabla empírica (173,130 transiciones), Bellman, traza vs Defector y barrido λ
│   ├── plot_learning.py                   # Curvas de adaptación en línea frente a rivales cambiantes (2 y 3 fases)
│   ├── run_tournaments.py                 # Evaluación multi-semilla: Axelrod 1980, Harper (2017) y Mega-Torneo
│   └── run_jacinto_taller6.py             # Benchmark de exploración segura UCB (Jacinto vs Mitcha, Taller VI)
│
├── tests/
│   └── test_ipd.py                        # Suite de 10 pruebas unitarias (MDP, Bellman <= 1e-6, olvido, Gary y Jacinto)
│
├── notebooks/
│   ├── evolucion_agentes_taller5.ipynb    # Cuaderno autocontenido (compatible con Google Colab y Jupyter)
│   └── markov.ipynb                       # Análisis exploratorio inicial de Cadenas de Markov
│
├── data/
│   └── tournaments_10seeds_and_harper.json # Resultados verificados de los torneos multi-semilla
│
├── assets/figures/                        # Gráficas generadas por los scripts experimentales
│   ├── resultados_experimento.png
│   ├── aprendizaje_olvido.png
│   └── aprendizaje_detalle_rl.png
│
├── docs/                                  # Informes técnicos y entregas formales (PDF)
│   ├── taller5_mitcha.pdf                 # Informe final Taller V (Mitcha)
│   ├── gary_expectimax.pdf                # Documento técnico de Expectimax H=2 + Markov (Gary)
│   └── talleres_previos/                  # Talleres I, II, III y IV
│
├── Dockerfile                             # Imagen reproducible en contenedor no-root (Python 3.12-slim)
├── docker-compose.yml                     # Despliegue endurecido con límites de recursos y healthcheck
└── requirements.txt                       # Dependencias (axelrod, numpy, matplotlib)
```

---

## Formulación del modelo MDP ($8 \times 4$)

En el Dilema del Prisionero Iterado, cada ronda otorga recompensas $R(A_t, O_t)$ según la matriz estándar de Axelrod ($T > R > P > S$ y $2R > T + S$):

| Jugada propia $A_t$ \ Rival $O_t$ | Cooperar ($C$) | Traicionar ($D$) |
| :--- | :---: | :---: |
| **Cooperar ($C$)** | $R = 3$ | $S = 0$ |
| **Traicionar ($D$)** | $T = 5$ | $P = 1$ |

### Espacio de estados, contextos y transiciones (`ipd/mdp.py`)
1. **Estados de memoria-1 ($\mathcal{S}$):** el resultado del turno anterior $s_{t-1} = (A_{t-1}, O_{t-1}) \in \{\mathrm{CC}, \mathrm{CD}, \mathrm{DC}, \mathrm{DD}\}$.
2. **Acciones y contextos ($\mathcal{S} \times \mathcal{A}$):** al elegir $A_t \in \{D, C\}$ desde $s_{t-1}$, se definen **$8$ contextos acción-condicionados** $(s_{t-1}, A_t)$.
3. **Estructura dispersa $8 \times 4$:** como el siguiente estado es $s_t = (A_t, O_t)$, la primera coordenada la fija nuestra propia jugada y la incertidumbre recae únicamente en la probabilidad condicional de cooperación del rival $p(s, a) = P(O_t = C \mid s_{t-1} = s, A_t = a)$:
   - Si $A_t = C$: transita a $\mathrm{CC}$ con probabilidad $p(s, C)$ y a $\mathrm{CD}$ con $1 - p(s, C)$.
   - Si $A_t = D$: transita a $\mathrm{DC}$ con probabilidad $p(s, D)$ y a $\mathrm{DD}$ con $1 - p(s, D)$.
4. **Prior empírico poblacional ($T_0$):** `collect_frequency_table()` simula un todos-contra-todos entre 30 estrategias diversas de Axelrod (`build_training_pool()`), recolectando exactamente $N = 173{,}130$ ventanas $(s_{t-1}, A_t) \to O_t$ sin entrenamiento por gradientes.
5. **Ecuación de optimalidad de Bellman:** `solve_bellman()` ejecuta *Value Iteration* ($\gamma = 0.90$, tolerancia $\|\Delta V\|_\infty \le 10^{-6}$):

$$Q^*(s, a) = p(s, a)\bigl[R(a, C) + \gamma V^*(a, C)\bigr] + \bigl(1 - p(s, a)\bigr)\bigl[R(a, D) + \gamma V^*(a, D)\bigr], \qquad V^*(s) = \max_{a \in \{D, C\}} Q^*(s, a)$$

Sobre el prior poblacional $T_0$, emerge de manera natural la política estacionaria $\pi_0 = [\mathrm{C}, \mathrm{D}, \mathrm{D}, \mathrm{C}]$ (*Win-Stay, Lose-Shift* / Pavlov).

![Resultados del modelo MDP, Bellman y barrido de olvido en Axelrod 1980](assets/figures/resultados_experimento.png)

---

## Detalle técnico de cada agente (`ipd/agents.py`)

### 1. `CloudMiope` — Etapa I (Taller IV, Sec. 7)
- ** Hipótesis:** estimar empíricamente $p_c = P(O_t = C \mid s_{t-1})$ tras 10 rondas de exploración alternante ($C, D, C, D, \dots$) y maximizar la utilidad esperada inmediata ($\gamma = 0$).
- **Limitación estructural:** el valor esperado a un turno cumple $E[R \mid D] = 4p_c + 1 > 3p_c = E[R \mid C]$ para todo $p_c \in [0, 1]$. Al ignorar el impacto futuro de traicionar, el agente siempre converge a $D$ tras la fase exploratoria.

### 2. `RulitoBellman` — Etapa II (Taller IV, Sec. 8)
- **Hipótesis:** incorporar descuento futuro ($\gamma = 0.90$) con proyección de 1 paso sobre conteos por estado $P(O_t = C \mid s_{t-1})$.
- **Limitación estructural:** mantiene exploración forzada en $t \le 10$ (traicionando en $t=2$ y activando castigo permanente en `Grudger`) y asume que la respuesta del oponente depende solo de $s_{t-1}$ y no de la acción actual $A_t$.

### 3. `ExpectimaxMarkovAgent` ("Gary") — Etapa III ([`docs/gary_expectimax.pdf`](docs/gary_expectimax.pdf))
- **Arquitectura híbrida:** combina búsqueda explícita **Expectimax** de horizonte $H = 2$ ($\gamma = 0.90$, 4 nodos intermedios `MAX` y 16 hojas) con una evaluación heurística exacta en las hojas basada en la Cadena de Markov inducida al jugar *Tit For Tat* frente al vector empírico del rival $E[s]$:

$$\vec{V}_{\mathrm{TFT}} = (I - \gamma P_{\mathrm{TFT}})^{-1} P_{\mathrm{TFT}} \vec{R}$$

- Sirve como cota de referencia de planificación por búsqueda frente a los métodos de programación dinámica y RL tabular.

### 4. `EmpiricalPolicyAgent` ("Base CDDC") — Etapa IV (Taller V, Secs. 1–2)
- Condiciona las transiciones en el par $(s_{t-1}, A_t)$ (matriz $8 \times 4$), elimina la exploración destructiva abriendo con $C$ (*Nice*) y aplica la política fija $\pi_0 = \mathrm{CDDC}$ derivada de $T_0$.
- **Falla ante rivales explotadores:** frente a `Defector`, al caer en $\mathrm{DD}$ intenta reconciliar jugando $\pi_0[\mathrm{DD}] = C$, alternando indefinidamente entre $\mathrm{CD}$ ($0$ pts) y $\mathrm{DD}$ ($1$ pt) porque su matriz $T_0$ es estática ($\eta = 0$).

### 5. `ForgettingTransitionRLAgent` ("Mitcha") — Etapa V ([`docs/taller5_mitcha.pdf`](docs/taller5_mitcha.pdf))
Agente central del Taller V. Parte del prior poblacional $\hat{p}_0(s, a)$ con un **ancla inicial ligera** $n_0 = 2.0$ y adapta $T_t$ en línea turno a turno:

1. **Aislamiento entre partidas (`reset_model()`):** al comenzar cada duelo ($t = 1$), restaura $(T_0, n_0)$ para impedir contaminación cruzada entre distintos oponentes de un torneo.
2. **Contador efectivo con olvido exponencial ($\lambda = 0.90$):** cada vez que se cierra una transición observada $(s_{t-2}, A_{t-1}) \to O_{t-1}$ en el contexto $(s, a)$:

$$n_k(s, a) = \lambda \, n_{k-1}(s, a) + 1, \qquad \eta_k(s, a) = \frac{1}{n_k(s, a)}$$

3. **Actualización convexa de la fila $(s, a)$ en $T_t$:**

$$T_k[(s, a), s'] = (1 - \eta_k) \, T_{k-1}[(s, a), s'] + \eta_k \, \mathbb{I}(s' = s_{\text{next}})$$

4. **Por qué el olvido es decisivo:** sin olvido ($\lambda = 1$), $n_k \to \infty$ y $\eta_k \to 0$, congelando al agente tras decenas de rondas. Con $\lambda = 0.90$, el contador efectivo está acotado por $n_\infty = \frac{1}{1-\lambda} = 10$, garantizando un **piso permanente de plasticidad** $\eta_k \ge 0.10$ y replanificando $\pi_t$ con *Value Iteration* ($\|\Delta V\|_\infty \le 10^{-6}$) en cada turno. Frente a `Defector`, corrige $\pi_t[\mathrm{DD}] \to D$ en el turno $t = 8$.

![Curvas de aprendizaje online con olvido exponencial](assets/figures/aprendizaje_olvido.png)

### 6. `SafeUCBForgettingRLAgent` ("Jacinto") — Etapa VI (Taller VI)
- Extiende a **Mitcha** añadiendo exploración dirigida *Upper Confidence Bound* (UCB) para escapar de óptimos locales en contextos poco visitados (por ejemplo, frente a `Alternator`), sin destruir alianzas cooperativas:
  - **Compuerta de exploración segura (*Safe Exploration Gate*):** si $s = \mathrm{CC}$ y $\hat{P}_t(O_t = C \mid \mathrm{CC}, C) \ge 0.85$, bloquea cualquier exploración y sigue estrictamente $\pi_t[\mathrm{CC}]$.
  - **Selección UCB fuera de cooperación estable:** elige $\arg\max_{a} \bigl[ Q_t^*(s, a) + c \sqrt{\ln(t+1) / (1 + N_t(s, a))} \bigr]$.

---

## Uso rápido desde Python

```python
import axelrod as axl
from ipd import (
    EmpiricalPolicyAgent,
    ForgettingTransitionRLAgent,
    build_training_pool,
    collect_frequency_table,
    compute_cumulative_avg_scores,
    solve_bellman,
)

# 1. Estimar prior poblacional T_0 (8 contextos) y política óptima base (CDDC)
freq = collect_frequency_table(build_training_pool(), turns=200, repetitions=1, seed=42)
bellman = solve_bellman(freq.p_coop, gamma=0.90)

# 2. Instanciar agente fijo (Base CDDC) y agente adaptativo con olvido (Mitcha)
base_cddc = EmpiricalPolicyAgent(policy=bellman.policy)
mitcha = ForgettingTransitionRLAgent(prior_p=freq.p_coop, initial_count=2.0, forgetting_factor=0.90)

# 3. Comparar frente a Defector (200 turnos)
for nombre, agente in [("Base CDDC", base_cddc), ("Mitcha", mitcha)]:
    rival = axl.Defector()
    axl.Match((agente, rival), turns=200, seed=42).play()
    media = compute_cumulative_avg_scores(agente.history, rival.history)[-1]
    print(f"{nombre:<10} vs Defector -> {media:.3f} pts/ronda")
```

---

## Ejecución del laboratorio web, experimentos y pruebas

### Opción A — Laboratorio web con Docker (recomendado / igual a producción)
```bash
docker compose up --build
```
Abre `http://127.0.0.1:8055` en el navegador.

### Opción B — Instalación y ejecución local con Python
Requisitos: **Python 3.10+**.

```bash
pip install -r requirements.txt

# Iniciar el laboratorio web interactivo en http://127.0.0.1:8055
bash taller5_web/run_web.sh
```

### Reproducir experimentos y figuras por consola
```bash
# 1. Tabla empírica T_0, solución de Bellman, traza vs Defector y barrido de lambda en Axelrod 1980
python3 experiments/run_experiment.py

# 2. Curvas de adaptación en línea frente a rivales no estacionarios (2 y 3 fases)
python3 experiments/plot_learning.py

# 3. Torneos multi-semilla: Axelrod 1980 (10 seeds), Harper (2017) y Mega-Torneo
python3 experiments/run_tournaments.py

# 4. Evaluación comparativa de exploración segura UCB (Jacinto vs Mitcha, Taller VI)
python3 experiments/run_jacinto_taller6.py
```

### Ejecutar la suite de pruebas unitarias
```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
```

---

## Licencia

Distribuido bajo la licencia incluida en [`LICENSE`](LICENSE).
