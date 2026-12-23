# BanditLabs — How It Works

## What the app is

BanditLabs is a small web app for a class project on reinforcement learning.
It shows **multi-armed bandits**.

A bandit is a set of arms (like machines). Each arm has a hidden average reward.
When you pull an arm, you get one noisy reward. You cannot see the hidden average.
You learn it only by pulling the arm.

The main question is: **should you keep using the arm that looks best, or test other arms to learn more?**
This choice is called the **explore vs. use** trade-off.

## Main parts

- **`app.py`** — The web server. It serves pages and a JSON API.
- **`banditlabs/simulation.py`** — The math. It runs all the simulations.
- **`banditlabs/wordmark.py`** — Makes the pixel-style logo.
- **`templates/`** — HTML pages.
- **`static/js/`** — Browser code. It sends requests and draws charts.
- **`static/css/`** — Styles.
- **`tests/`** — Tests for the simulation.

The app uses **Flask** for the web server and **NumPy** for the math.
There is no database and no outside service. All data stays in memory on your machine.

## What happens when you start the app

1. You run `python app.py`.
2. Flask starts on `http://127.0.0.1:5000`.
3. You open the page in a browser.
4. Flask renders one of five pages with `render_template`.
5. The page loads shared JavaScript (`charts.js`, `common.js`) and one page script.

The port can be changed with the `BANDITLABS_PORT` environment variable.

## The five pages

| Page | Path | What it does |
| --- | --- | --- |
| Manual | `/` | Explains the problem and the four strategies. |
| Live arena | `/arena` | You watch one strategy pull arms one at a time. |
| Benchmark | `/benchmark` | Compares the strategies over many runs. |
| Drift lab | `/drift` | Same comparison, but the hidden values move. |
| Reference | `/methods` | Lists the rules, testbed recipe, and sources. |

## The four strategies

All four strategies answer the same question: which arm do you pull next?

1. **ε-greedy**
   Most of the time, pick the arm with the best estimate.
   With probability ε (a small chance), pick a random arm instead.

2. **Optimistic initial values**
   Start every arm with a high guess, like 5.0.
   Real rewards look like a disappointment, so you try other arms.
   Over time the guesses become realistic.

3. **UCB (upper confidence bound)**
   Add a bonus to arms you have tried less.
   An arm with high reward or high uncertainty looks good.
   It tries every arm at least once.

4. **Gradient bandit**
   Keep a score (preference) for each arm.
   Pick arms with a softmax rule: higher score, higher chance.
   Move scores toward arms that get good rewards.

## The loop inside the math (`simulation.py`)

Each strategy shares the same loop:

1. **Choose** an arm with the strategy's rule.
2. **Pull** the arm and draw a noisy reward.
3. **Observe** the reward.
4. **Update** the arm's estimate (or score) toward the reward.

This repeats for many steps.

The code runs many separate bandit problems at the same time with NumPy arrays.
The array shape is `(runs, arms)`. One formula updates all runs at once.
This makes the benchmark fast.

### Two reward types

- **Normal**: hidden means are random values from N(0, 1).
  Each pull returns mean + noise from N(0, 1).
- **Bernoulli**: hidden means are chances from 0.1 to 0.9.
  Each pull returns 1 with that chance, else 0.

### Drift

In the normal testbed, hidden means do not change.
In the drifting testbed, every hidden mean takes a small random-walk step after each pull.
So old evidence becomes stale. A strategy must learn and re-learn at the same time.

### Random seed

Every experiment takes a seed (a number). The same seed gives the same result.
This makes results repeatable.

## Page by page flow

### 1. Live arena (`/arena`)

This runs **one** bandit problem, one pull at a time.

Flow:

1. The page opens and calls `POST /api/arena/new` with your settings.
2. The server creates an `ArenaSession` and returns an `session_id`.
3. You press **Step once**, **Step 10**, or **Play**.
4. The page calls `POST /api/arena/step` with the `session_id` and the step count.
5. The server picks an arm, draws a reward, and updates the strategy.
6. The server returns a **snapshot**: counts, estimates, rewards, and curve points.
7. The page draws the arm bars, last pull, recent pulls, and a line chart.

You can also:

- **Switch strategy**: this starts a new episode.
- **Reveal true means**: this shows the hidden values so you can compare truth to the estimate.
- **Change settings**: this also starts a new episode.

Sessions are stored in memory. The server keeps at most 64 sessions.
If a session is gone, the API returns 404 and the page starts a new one.

### 2. Benchmark (`/benchmark`)

This compares several strategies on the same bandit problems.

Flow:

1. You set arms, pulls, runs, seed, reward type, and strategy settings.
2. The page sends `POST /api/benchmark/run`.
3. The server runs all strategies over many independent runs.
4. The server returns averages, curves, and a short written insight.
5. The page shows a scoreboard table and three charts:
   - average reward
   - percent of optimal pulls
   - cumulative regret

**Regret** means the reward you lost by not picking the best arm.
Lower regret is better.

The server uses separate random streams for the testbed, each strategy's rewards, and each strategy's choices.
This keeps the comparison fair.

### 3. Drift lab (`/drift`)

This is a fixed drifting experiment.

- All arms start equal.
- After every pull, each hidden mean moves a little.
- The server compares five rules: ε-greedy with sample average, ε-greedy with constant step size, UCB, optimistic starts, and the gradient bandit.

Flow:

1. You set horizon, runs, seed, drift size, ε, and α.
2. The page sends `POST /api/drift/run`.
3. The server runs the drifting benchmark and returns results plus one moving testbed path.
4. The page shows the scoreboard, charts, and a comparison between sample average and constant α.

The key lesson: with moving arms, a constant step size often tracks better than a sample average.
A sample average keeps all old rewards, so it reacts slowly to change.

## The API endpoints

| Method | Path | Input | Output |
| --- | --- | --- | --- |
| POST | `/api/arena/new` | Arena settings | New snapshot |
| POST | `/api/arena/step` | `session_id`, `count` | New snapshot |
| POST | `/api/benchmark/run` | Benchmark settings | Results |
| POST | `/api/drift/run` | Drift settings | Results |

### Error handling

- Bad settings raise `ConfigError`. The API returns status 400 with a message.
- A missing session returns status 404.
- A request over 64 KB returns status 413.
- The page shows errors in a small toast message.

The server adds basic security headers. API responses are not cached.

## How input is checked

`simulation.py` checks every value the user sends:

- Numbers must be in a set range.
- Choices must be in a fixed list (for example, strategy names).
- Missing values use defaults.

This keeps bad input from breaking the math.

## How the charts work

`static/js/charts.js` draws line charts on an HTML canvas.
It has no outside library.
It handles axes, labels, tooltips, and resizing.
The same chart class is used on every page.

`static/js/common.js` holds shared helpers:

- sending JSON requests
- showing toasts
- formatting numbers
- filling the scoreboard table
- opening the mobile menu

## The whole flow in one line

**Browser → Flask API → simulation.py (NumPy math) → JSON snapshot → browser draws tables and charts.**

The browser asks. The server calculates. The page shows the result.
