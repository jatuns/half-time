# half-time

Predicts how a football match will end from its pre-match odds and current score. Built out of curiosity, for fun. It is not betting advice.

![Win probability through the match](reports/live_probability.png)

## How it works

1. The bookmaker margin is removed from the 1X2 and over/under 2.5 odds, which gives the expected goals for each team.
2. A Poisson regression turns those expected goals and the half-time score into expected second-half goals.
3. The result is a matrix of possible scores. Match result, over/under, both teams to score, comebacks and likely final scores are all read from that one matrix, so they never contradict each other.

## Results

| Split | Period | Matches |
|---|---|---|
| Training | 2005 to June 2022 | 125,955 |
| Validation (model selection) | 2022/23 season | 7,557 |
| Test | July 2023 to September 2026 | 22,961 |

Accuracy at half-time on the test matches:

| Market | Model | Half-time score only | Always the most frequent outcome |
|---|---|---|---|
| Match result (1/X/2) | **61.4%** | 58.8% | 43.3% |
| Over/under 2.5 goals* | **71.1%** | 70.1% | 54.6% |
| Both teams to score* | **64.2%** | 61.2% | 57.5% |
| Second-half result | **43.6%** | 38.2% | 37.1% |
| Goal in the second half | 78.9% | 78.9% | 78.9% |

\* Excludes matches where the outcome was already decided at half-time.

- The simple rule "a first-half goal means over 2.5" is right 67.2% of the time on the same matches, against 71.1% for the model.
- The most likely final score is exactly right 22.8% of the time. Predicting no further goals is right 21.1% of the time.
- LightGBM was also tested and did not beat this simpler model on the validation season.
- Full results are in [`reports/test_markets.csv`](reports/test_markets.csv), with a breakdown by league in [`reports/league_report.csv`](reports/league_report.csv).

![Calibration](reports/calibration.png)

## Decision rule

At any point in a match, the rule either makes one call or passes. It takes the most likely outcome among match result, over/under 2.5 goals and both teams to score, and skips:

- outcomes the score has already decided;
- outcomes above 90%, which are as good as settled;
- everything, if no remaining outcome reaches 67%.

The 67% threshold is the lowest one that was right at least 80% of the time on the 2022/23 season. On the test matches at half-time:

| Rule | Matches with a call | Calls that were right |
|---|---|---|
| **Goal model** | 80.2% | **78.9%** (expected 79.2%) |
| Half-time score only, similar coverage | 76.0% | 78.6% |

![Decision rule](reports/decision_rule.png)

- Most of this accuracy comes from the score itself. For the same number of calls, the goal model is only about one percentage point better than a rule that knows nothing but the half-time score.
- The most common call is "two or fewer goals" (35% of calls, 82.9% right). The rule never called a draw at half-time.
- The first target tried was 75%. It was dropped because the rule then almost never passed; the 80% target was chosen from the 2022/23 season, after the test result for 75% had been seen.
- Being right often is not the same as beating the odds, which has not been measured.
- The threshold was set at half-time. At other minutes it is untested, like the probabilities themselves.

The full breakdown is in [`reports/decision_rule.csv`](reports/decision_rule.csv). `python tune_decision.py` reproduces it and needs `data/raw/Matches.csv`.

## Limitations

- Most of the information comes from the pre-match odds. The half-time score has only a small effect on the scoring *rate*.
- The dataset has no in-play odds, so whether the model can beat a bookmaker **has not been measured**.
- The dataset has no goal times. Predictions away from half-time assume a constant scoring rate within each half and have not been tested.
- Stoppage time and red cards are not modelled.

## Getting started

```
git clone https://github.com/jatuns/half-time.git
cd half-time
pip install -r requirements.txt
python predict.py --odds 1.60 4.00 5.50 --over-under 1.80 2.00 --score 0-1 --minute 45
```

The trained model is included, so predictions need no further data.

To retrain, download `Matches.csv` from [xgabora/Club-Football-Match-Data](https://github.com/xgabora/Club-Football-Match-Data) (MIT) into `data/raw/`, then run:

```
python train.py    # train and evaluate
python charts.py   # redraw the charts
```

The included model was refitted on all the data after testing. The results above come from the version trained only on matches up to June 2022.

## Live matches

`live.py` fetches matches in play from [API-Football](https://www.api-football.com), predicts their outcome, applies the decision rule and logs both before the match ends.

1. Get a free API key, copy `.env.example` to `.env` and add it as `API_FOOTBALL_KEY`. Git ignores `.env`.
2. Run the commands you need:

| Command | Purpose |
|---|---|
| `python live.py --demo` | Try it without a key, on invented matches |
| `python live.py --check` | Verify the key, league ids and odds markets |
| `python live.py` | Predict the matches in play |
| `python live.py --watch 10` | Repeat every 10 minutes |
| `python live.py --watch 10 --jev` | Also ask Jev for a decision |
| `python live.py --settle` | Fetch final scores and grade the predictions |

### Leagues

By default the scripts follow the Premier League, La Liga, Serie A, Bundesliga, Ligue 1, the Turkish Super Lig and the Champions League. Use `--leagues` with API-Football league ids to follow others, for example `--leagues 94` for the Portuguese Primeira Liga.

| League | Test matches | Match result accuracy at half-time |
|---|---|---|
| Bundesliga | 927 | 64.0% |
| Ligue 1 | 936 | 63.9% |
| Serie A | 1,160 | 62.2% |
| La Liga | 1,171 | 61.9% |
| Premier League | 1,160 | 61.8% |
| Super Lig | 1,026 | 61.8% |
| Champions League | not in the dataset | not measured |

The model is trained on all 22 leagues with half-time scores. Training on only the six domestic leagues above was tested and gave no measurable improvement.

Champions League predictions rely on the same odds-based method but have not been validated. In December 2026 the API reported no odds coverage for the current Champions League season; without odds, a match gets no prediction.

### Dashboard

`dashboard.py` shows the same predictions and the current call in the browser, with the win probability for every minute so far.

```
python dashboard.py --demo    # replay an invented match, no key needed
python dashboard.py           # follow today's matches
```

It checks the score every 3 minutes (`--every` changes this), and only while a match is on. Between checks it advances the clock itself and recomputes the probabilities, which costs no requests. If the requests left today would not last until the final whistle, it checks less often. The page is served to your own computer only, and the computer has to stay awake.

### Requests and stored data

One request returns every live match. Pre-match odds take one more request per match and are then cached. The free plan allows 100 requests per day and 10 per minute; `live.py` pauses at the per-minute limit and stops before the daily quota runs out.

Predictions, goal times and cards are stored in `data/live/`, which Git ignores.

The free plan only serves fixtures from yesterday to tomorrow, so run `--settle` no later than the day after a match.

The live pipeline has been checked against the real API on matches in play.

## Jev as an alternative decision step

[Jev](https://docs.typesafe.ai) is a hosted model from TypeSafe AI that answers typed questions with probabilities. Here it chooses from the same calls as the built-in rule, or passes. To measure whether it adds anything, it answers the same questions twice:

- **Jev alone** sees the minute, score, pre-match odds and, in live matches, red cards.
- **Jev + goal model** also sees the goal model's probabilities.

Team names are left out so that Jev cannot recall the result of a past match.

To use it, add a [TypeSafe key](https://console.typesafe.ai/keys) to `.env` as `TYPESAFE_API_KEY`. Jev is a paid service, priced at $0.042 per million input tokens in December 2026.

`backtest_jev.py` compares the goal model, Jev alone and the two together on past matches at half-time. It uses the goal model trained only on matches up to June 2022, and needs `data/raw/Matches.csv`.

```
python backtest_jev.py --dry-run    # show a request and the estimated cost
python backtest_jev.py --n 1000     # about 0.7 million tokens, roughly $0.03
```

The comparison has not been run yet, so there are no Jev results to report.

## Tests

```
python test_model.py
python test_live.py
python test_jev.py
python test_decision.py
python test_dashboard.py
```
