# From search to learning: building intelligent agents

**English** | [中文](README.zh-CN.md)

For the 8-puzzle, I could explain why my heuristic worked. Each tile has to travel at least its Manhattan distance to get home. For 2048, I gave each empty square two points and each pair of matching neighbors one. I had no good argument for that ratio.

When we covered linear regression a few weeks later, I went back to the same three features and fitted the weights from game data. **The first model scored 1,934 points per game. My original player scored 9,932.** I spent the last part of this project trying to understand why.

![Mean 2048 score as the search budget and evaluation function change](figures/planning.png)

Along the way I ran into a similar question in three other assignments. What does the number I measure actually tell me about the task?

- **Hand signs.** At eight epochs the CNN led the MLP by 24.1 percentage points. After 24 epochs the gap was 16.7 points. I had stopped the first comparison while the MLP was still improving.
- **Copying strings.** A Transformer trained on lengths 4–10 copied just 1 of 512 length-12 strings correctly. With length 12 included in training, the same architecture copied all 512.
- **Customer service.** On the course's recorded multi-step tasks, every successful ReAct run used at least two tool calls. The greedy agent was allowed one.

## 1. What counts as a good decision?

The part of PEAS I kept coming back to was the performance measure. In the puzzle I can check the path against an exact answer. In 2048 I have to play out the game. For a customer asking to cancel an order, I have to check the store after the conversation.

| Task | Performance | Environment | Actions | Observations |
| --- | --- | --- | --- | --- |
| 8-puzzle | Legal shortest path within budget | Deterministic board | Slide blank | All nine cells |
| 2048 | Accumulated merge score | Random tile after each move | Four directions | Current board |
| Retail | Correct final store state | Customer and store, sometimes faulty tools | Ask, read, write, finish | Messages and tool replies |

## 2. How much search does a better heuristic save?

I ran BFS backward from the goal, with the blank in the top left. That gave me the shortest distance to all 181,440 reachable boards. I sampled 12 boards at each of seven distances and used the same boards for every solver. Only the evaluator had the distance table.

For A* I tried counting misplaced tiles and summing Manhattan distances. I left out the blank in both. Each misplaced tile contributes at least one to the second estimate, and one slide can reduce the sum by at most one. That gives A* a tighter lower bound while keeping the heuristic consistent.

![Expansions and fraction solved by shortest path length](figures/search.png)

| Method | Solved / 84 | Shortest / 84 | Median expansions at depth 16 | Median peak frontier at depth 16 |
| --- | ---: | ---: | ---: | ---: |
| DFS | 10 | 0 | 50,000 | 32,487 |
| BFS | 56 | 56 | 10,491.5 | 5,444 |
| A* misplaced | 72 | 72 | 603.5 | 373.5 |
| A* Manhattan | 84 | 84 | 139.5 | 98.5 |

At depth 16 all three shortest-path methods succeeded. Manhattan A* expanded about **1/75 as many states as BFS** by the ratio of medians. At depth 28, A* with misplaced tiles ran out of its 50,000 expansions on every board. Manhattan A* solved all 12 with a median of 7,319.5 expansions.

I replayed every path. DFS found ten legal solutions, none optimal. It marks states on discovery, so the first route to a state sticks. Failed attempts count toward the expansion medians. The frontier column counts pending entries and excludes the visited set and parent map.

[Solver](search/puzzle.py) · [All 336 attempts](results/search.json)

## 3. How far should I look ahead in 2048?

I scored the board after sliding the tiles, just before the next tile appeared. My rule was $S + 2E + M$. To get $S$, I laid weights from 15 down to 0 in a snake pattern and averaged them using tile values as weights. This favors large tiles in the top left. $E$ counts empty cells and $M$ counts equal nonzero neighbors horizontally and vertically.

### Which feature mattered most?

I removed one term at a time without changing the other weights. I also let the player look ahead one more move. In each case I played the same 20 seeds.

| Policy, seeds 100–119 | Mean score | Median | Games reaching 1024 / 20 |
| --- | ---: | ---: | ---: |
| One move | 9,932 | 7,974 | 7 |
| Without snake | 7,175 | 7,090 | 5 |
| Without empty cells | 5,435 | 5,068 | 2 |
| Without adjacent pairs | 2,295 | 2,322 | 0 |
| Two moves, worst location | 18,162 | 15,898 | 17 |
| Two moves, uniform location | 19,959 | 16,382 | 19 |

Removing matching pairs cost me about 7,637 points per game, more than removing empty cells. The weight of a feature told me very little about how much I would miss it.

For the two-move player I enumerated every possible spawn and took the best reply to each one. Both versions use a 90% chance of a 2 and a 10% chance of a 4. The conservative player assumes the worst location for each value. Expectimax averages over empty cells, which matches the simulator. It beat the one-move player on 17 of 20 seeds.

### What if I can only finish part of the search?

My homework agent used a timer. For this comparison I counted calls to the evaluation function so the same budget would work on another laptop. I always finished the first pass. If the second ran out of calls, I used the first pass for all directions.

| Evaluations allowed per move | 4 | 64 | 128 | 256 | 512 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two-move sweeps completed | 0.1% | 14.1% | 40.8% | 93.2% | 100% |
| Mean game score | 9,932 | 13,288 | 15,323 | 17,369 | 19,959 |

A nearly full board can be cheap to search because there are few places to put a tile. At 128 evaluations per turn, the player finished both passes on 40.8% of turns and averaged 15,323 points. Each budget led to a different set of boards, even with the same stream of random numbers.

[Game](planning/game.py) · [Policies](planning/bench.py) · [Budget sweep](planning/budget.py) · [Games](results/game.json) · [Budgets](results/budget.json)

## 4. Did I stop the MLP too early?

I could write down useful features for 2048. For a 28 × 28 image of a hand, I had a harder time saying which pixels distinguished one letter from another. I compared a 256-unit MLP on flattened pixels with a CNN that reused small filters across the image.

At epoch 8 the MLP was still getting better. I reran both models for 24 epochs and checked the same two fixed checkpoints. The first eight epochs reproduced my original results.

| Model | Parameters | Train at 8 | Test at 8 | Train at 24 | Test at 24 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP | 207,128 | 85.44% | 69.19% | 98.94% | 75.99% |
| CNN | 226,840 | 99.97% | 93.25% | 99.99% | 92.69% |

![Training accuracy across 24 epochs and per-letter test recall](figures/vision.png)

The MLP gained 6.8 points on the test set. By epoch 24 it got almost every training image right and still missed about one test image in four. The CNN had its own weak spots. It read T as X 47 times. With one seed I would read little into its 0.56-point decline.

Both models saw the same 27,455 training images in the same order. I found no identical pixel arrays across the training and 7,172 test images. Related photos may still look very similar. The left plot includes dropout during training. The table uses the weights at that epoch with dropout off. Depth and parameter count also differ, so this comparison cannot isolate convolution alone.

[Training](perception/bench.py) · [Checkpoints and confusion matrices](results/vision.json)

## 5. A copy model that failed two symbols later

For seed 4701, the loss on the last training batch was below 0.001. I tried a longer input. At length 12 the model got 84.2% of tokens right but finished only **one** string correctly. I checked the causal mask, repeated training with two more seeds and then changed the range of lengths in training.

Each cell below counts exact copies out of 512. All four models saw the same evaluation strings at each length. Length excludes the start and end symbols. Exact match includes the final EOS.

| Training lengths | Seed | 10 | 11 | 12 | 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4–10 | 4701 | 512 | 290 | 1 | 0 |
| 4–10 | 4702 | 511 | 114 | 3 | 0 |
| 4–10 | 4703 | 512 | 130 | 2 | 0 |
| 4–12 | 4701 | 512 | 512 | 512 | 0 |

![Exact match across training runs and token accuracy by position](figures/copy.png)

For seed 4701 trained through length 10, the first nine symbols were correct in every length-12 example. The twelfth was correct only 23 times. Feeding the true prefix at each step raised token accuracy from 84.2% to 85.1%. The model struggled even when I removed earlier prediction errors.

Training through length 12 fixed those 512 examples. At length 16 it still failed every exact match. I kept the architecture, batch size and 1,500 updates fixed. The wider range changed the examples and increased the expected number of training tokens. I only ran that control once.

I implemented one encoder and one decoder block. The decoder masks future positions before softmax and reads the encoder through cross-attention. I compared attention outputs and gradients with PyTorch SDPA, then changed the suffix of a decoder input and checked that earlier logits stayed the same.

[Model and generation](transformer/copy_task.py) · [Four runs and position counts](results/copy.json)

## 6. What could the customer service agent actually do?

I used 420 **course-provided reference runs** of Claude Haiku 4.5. Each configuration has 35 tasks and three trials per task. I wrote the analysis and a small local tool example. I did not run a live model.

The greedy policy can call one tool and cannot ask the user for another message. ReAct can ask questions, inspect tool replies and act again. This matters if an agent has to look up an order before changing it.

| Policy | Complete | Ask | Multi | Overall | Passed all 3 / 35 | USD per success |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 17/30 | 18/36 | 3/39 | 38/105 | 12 | 0.00761 |
| Tuned greedy | 26/30 | 18/36 | 3/39 | 47/105 | 15 | 0.00676 |
| ReAct | 30/30 | 36/36 | 34/39 | 100/105 | 31 | 0.01223 |
| ReAct, 30% tool faults | 29/30 | 32/36 | 26/39 | 87/105 | 22 | 0.01493 |

![Task breakdown and token cost per successful request](figures/retail.png)

Tuning the greedy prompt added nine passes on complete requests and none in the other two categories in aggregate. ReAct passed 34 multi-step trials. **All 34 used more than one tool call.** The observed gap covers both the policy and the actions it was allowed to take. The traces cannot tell me how ReAct would perform under the same one-call limit.

Across all tasks ReAct made 271 calls against 41 for greedy. It had more passes on 23 tasks, tied on 12 and lost on zero. The two-sided paired sign test gives $p=2.38 × 10^{-7}$. Tuned greedy improved on four tasks and tied on 31 ($p=0.125$).

With tool faults, ReAct passed 87 of 105 trials, yet only 22 of 35 tasks passed all three times. For a repeat customer I would want both numbers. Cost includes failed attempts. The intervals resample whole tasks so the three trials stay together.

[Trace analysis](agents/evaluate.py) · [Aggregates](results/retail.json) · [Local example with a timed-out write](agents/loop.py)

## 7. Back to 2048: can I learn those three weights?

The AlphaGo lecture gave me a small experiment I could try with my existing code. I kept the search tree and replaced only the score at its leaves. I collected 37,878 boards from 60 games played by the hand-tuned one-move player. For each board I summed the points earned over the **next 16 moves**, excluding the move that produced the board. Then I fitted a linear regression.

### Why did the fit give an empty square −30.89 points?

A crowded board late in a game can have much larger merges than an open board early on. I wondered if the regression was picking up the stage of the game. I divided the target by the sum of all tiles on the board and fitted it again. The empty-cell weight changed sign to +0.367. The two coefficients use different units.

| Evaluation rule | First 20, one move | First 20, two moves | Fresh 20, one move | Fresh 20, two moves |
| --- | ---: | ---: | ---: | ---: |
| Hand-tuned | 9,932 | 19,959 | 9,320 | 21,751 |
| Raw future points | 1,934 | 2,406 | 1,938 | 2,290 |
| Points / board sum | 9,062 | 19,614 | 10,408 | 18,698 |

I chose the second target after seeing the first 20 seeds. On fresh seeds 200–219, the scaled two-move player beat the hand-tuned version in 7 of 20 games. Its average difference was −3,053 points. The paired bootstrap interval ran from −7,349 to +1,096, so I cannot claim an improvement over hand tuning.

### Was the original model bad at prediction?

On another 20 games from the original player, I checked 12,034 boards. I converted scaled predictions back to points before measuring absolute error. Always predicting the training mean missed by 150.8 points on average. Raw regression missed by **143.9** and the scaled model by **412.4**.

![Point prediction error and full-game scores on separate held-out sets](figures/diagnostic.png)

I also tried every legal move on 491 sampled boards. After each candidate I handed control back to the original player for up to 16 moves, averaging 16 random continuations. The raw and scaled players picked moves worth almost the same future points under that setup, 260.7 and 260.4. When each player had to keep making its own decisions for an entire game, their scores were far apart.

That distinction changed how I read the regression result. The labels describe what the original player would do next. Once I deploy the fitted weights, the model has to live with its own choices. These checks leave open how much of the gap comes from the short horizon, the omitted immediate reward or the boards each policy visits.

[Fit](planning/bench.py) · [Holdout](planning/holdout.py) · [Prediction and rollout code](planning/diagnose.py) · [Paired games](results/holdout.json) · [Board-level results](results/diagnostic.json)

### Would a more flexible model help?

The linear model gives an empty cell the same weight on every board. I wanted to see whether the value of that cell might depend on the other two features. I tried a decision tree, a 64-tree random forest and a small MLP. I kept the 37,878 training boards, three input features and 16-move horizon fixed.

I measured mean absolute error in points on 12,034 boards from the original player. The four columns on the right show mean game scores on seeds 200–219. Each pair compares predicting points directly with predicting points divided by the board sum. I converted scaled predictions back to points for MAE.

| Model | MAE raw | MAE scaled | One move raw | One move scaled | Two moves raw | Two moves scaled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear regression | 143.9 | 412.4 | 1,938 | 10,408 | 2,290 | 18,698 |
| Decision tree | 145.0 | 249.6 | 1,618 | 4,450 | 4,404 | 10,046 |
| Random forest | 144.4 | 250.3 | 2,352 | 4,480 | 4,370 | 9,989 |
| MLP | 144.5 | 234.1 | 2,884 | 2,443 | 4,953 | 7,161 |

![One- and two-move scores for each model and training target](figures/models.png)

The answer depended on the target. With raw points and two moves of search, all three new players beat raw linear regression. The MLP more than doubled its score, from 2,290 to 4,953. Once I scaled the labels, linear regression led the learned players at 18,698. The hand-tuned player still had the highest two-move average at 21,751.

I checked one detail that was easy to miss. The scaled tree gave several moves the same top score on 75.7% of its one-move turns. My code took the first legal one in a fixed order. When I let the original heuristic break only those ties, the average rose from 4,450 to 5,976. On the scaled forest the same change added just 29 points. These two checks use a hybrid player and are separate from the table.

I used the same 20 game seeds throughout this comparison and fitted each configuration once. The best tree and forest scores were only 57 points apart. I would treat those two as close on this sample. The clearer result is that changing the target changed which model I would pick.

[Regressors and batched search](planning/models.py) · [Game records](results/models.json) · [Paired comparisons and tie checks](results/comparison.json)

## 8. What I would check first next time

I would keep the original player around. Without it I might have picked the regression with the lowest error and stopped there. For the copy task, the most useful test cost almost nothing. I added two symbols to the input and checked where the first mistake appeared.

## Limits

The 2048 comparison uses small seed sets and three hand-designed features. I borrowed the idea of evaluating a leaf from the AlphaGo lecture. I did not implement MCTS or self-play. The image classifier, copy model and retail agent are separate experiments. No model weights pass between them.

## Reproduce the results

I ran these experiments on a Mac CPU with Python 3.11.18, PyTorch 2.15.0, NumPy 2.4.6 and Matplotlib 3.11.2.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./run_all.sh tests
./run_all.sh figures
./run_all.sh public
```

Use `./run_all.sh models` for the tree, forest and MLP comparison alone. The public run regenerates search, 2048 and the four copy runs. It uses the included image and retail summaries for those plots. With authorized course inputs, use `COURSE=/path/to/AI ./run_all.sh all`.

<details>
<summary>Experiment settings, input files and result checks</summary>

All paths are relative to this project. The default shell runner uses `python3`. Set `PYTHON` to an interpreter path to override it. For example, on the original machine:

```bash
SKLEARN_PYTHON=/opt/anaconda3/bin/python PYTHON=/opt/anaconda3/envs/hpf/bin/python COURSE="$HOME/Desktop/AI" ./run_all.sh all
```

| Command | New output in results/ | Inputs |
| --- | --- | --- |
| `./run_all.sh tests` | No writes | CPU only |
| `./run_all.sh figures` | No new JSON, writes seven PNGs | Included JSON |
| `./run_all.sh models` | models, comparison | Generated boards plus included holdout and diagnostic JSON |
| `./run_all.sh game` | game, budget, holdout, diagnostic, models, comparison | Generated boards |
| `./run_all.sh public` | game suite, search, copy | Generated boards and tokens |
| `./run_all.sh private` | vision, retail | Course files below |
| `./run_all.sh all` | All ten JSON files | Both sets of inputs |

All benchmark modes redraw the figures at the end. Run in a clean working tree if you want to compare results with the checked-in snapshot. The Markdown tables describe that snapshot and do not auto-update. CPU timings and neural training can vary across versions. No API key or accelerator is needed.

### Course inputs

The default COURSE is `$HOME/Desktop/AI`. Use authorized local copies only. Do not commit the course files, solution templates, personal identifiers, messages or private traces.

- `$COURSE/hw/coding hw/C3/train.csv` and `test.csv` contain a label followed by 784 grayscale pixels. The published run has 24 observed labels. Class IDs follow the original alphabet numbering.
- `$COURSE/hw/coding hw/C5/coms4701-project-starter.zip` must contain `coms4701-project/data/runs.json`. The analyzer reads JSON directly from the archive. It never executes starter code.

The image benchmark uses a PyTorch rewrite for the MLP and CNN. The copy benchmark uses a compact encoder-decoder with equal-length sequences per batch and variable length across updates. The game uses a depth cap of two player moves and exact chance enumeration. None of these scripts is a drop-in graded submission.

### Experiment details

**Image comparison.** The only training seed was 4701. The MLP uses one hidden layer of width 256. The CNN applies two 3 × 3 convolutions with 32 and 64 filters, each followed by ReLU and 2 × 2 max pooling, then a hidden layer of width 128. Both use dropout 0.3, Adam at 0.001, batches of 128 and pixel values divided by 255. The same permutation seed drives both loaders. Checkpoints at epochs 8 and 24 store counts only. The confusion matrix uses epoch 24. The decision to extend training followed the initial eight-epoch result, so treat this as an exploratory comparison. Exact pixel hashes cannot rule out shared source photos.

**Copy control.** Width 64, four heads, sinusoidal positions, feed-forward width 128, 24 content symbols, Adam at 0.002 and 1,500 updates of 64 examples. Each batch draws one length uniformly. Seeds 4701–4703 change both initialization and training samples. Evaluation seeds are 9000 plus payload length for every run. The fourth run uses 4701 with a wider length range. EOS is counted and an early stop makes all subsequent positions misses. Loss is the last batch every 100 updates. Forward and backward attention checks use double precision.

**Decision diagnostic.** Seeds 0–59 supply the training labels, 100–119 the exploratory comparisons, 200–219 the paired full games and 300–319 the forecast and action checks. For the last group I replay the hand-tuned greedy policy. Forecast errors pool positions, so longer games contribute more. The constant baseline is the mean label from training. Scaled predictions are multiplied by board mass before measuring errors.

At turns 0, 25, 50 and so on I keep boards with at least two legal choices. For each board, every candidate gets the same 16 random streams. Each continuation starts with a spawn, then uses the original hand-tuned policy. The field `chosen` is the average future score excluding the candidate move. Add `immediate` to include that merge. The simulation stops after 16 further moves or game over. The field `best` is the maximum sampled mean across legal moves, subject to sampling noise. These boards within a game are correlated.

**Nonlinear models.** Use `./run_all.sh models` after installing requirements. On the original Mac, scikit-learn 1.7.2 and NumPy 2.3.5 were in a separate Python 3.13 environment. Set SKLEARN_PYTHON to select that environment if necessary. The original training and evaluation boards are regenerated using the same hand-tuned policy. Inputs are snake score, empty count and adjacent matching pairs. Board mass enters the scaled label and the conversion back to points for MAE only. Both targets exclude the immediate reward.

| Regressor | Fixed settings |
| --- | --- |
| Decision tree | Depth 8 at most, at least 32 samples per leaf |
| Random forest | 64 bootstrap trees, depth up to 10, 16 samples per leaf, two features per split |
| MLP | ReLU hidden layers of 64 and 32 units, standardized inputs and target, Adam 0.001, batch 256 |

The first raw MLP hit the original 100-epoch limit. I raised the cap to 400 for both targets. The training loss stopping rule uses a tolerance of 0.00001 and a patience of ten epochs. All three regressors use random state 4701. I used one fit per configuration and did no hyperparameter search. These comparisons reuse seeds 200–219 for play and 300–319 for prediction. They are exploratory, with no new test split.

The script evaluates all live games in batches. For two moves it averages over spawn outcomes after taking the highest-scoring reply to each outcome. Terminal replies receive −10,000 as in the original engine. Scores within absolute and relative tolerance 1e−12 of the maximum count as tied. The first legal move in left, up, right, down order wins a tie. A separate one-move check for trees and forests uses the hand-tuned score only among tied moves. That check is a hybrid policy. The tie rate pools turns. Game averages and paired differences weight each seed equally.

The runner checks batched scores against direct enumeration and replays two seeds with the linear hand-tuned evaluator before fitting. The comparison script reads the existing linear baseline and computes paired game-score intervals over 10,000 seed resamples. Holdout numbers come from uncapped and capped trials alike. Each game is limited to 2,000 moves.

**Retail.** The handout prices per million tokens in USD are 1 input, 5 output, 0.10 cache read and 1.25 cache write. Dollar cost per success includes all trials. Tool counts include executed tool calls only. An extra user message can be a courtesy reply, so the multi-step comparison counts tool calls directly. The sign test drops tied task pass counts. Bootstrap intervals use 10,000 task or seed resamples, with seed 4701.

### What to inspect

- Search runs validate the reachable set size, diameter, legality and optimality for BFS and both A* variants. Fields `moves: null` and `expanded: 50000` denote budget exhaustion. The memory proxy counts queue entries, including stale heap entries.
- In the game results `leaves` counts calls to the evaluator, `deep` counts fully completed two-move decisions, and `capped` marks unfinished games. The terminal reply score is −10,000. The linear fit stores weights in snake, empty, pairs, intercept order. Legal moves at a fixed depth share an intercept, which is omitted for ranking. Selection maximizes the leaf estimate without adding immediate points. Scores still count all merges.
- The holdout script uses the fitted coefficients in game.json. Keep seeds paired when computing differences. Reusing the same seeds for future model selection would make these exploratory again.
- The copy output stores the last batch loss every 100 steps. At each length there are 512 independently sampled examples, with possible repeated strings. Exact match includes EOS. The confusion matrix in vision.json is indexed by the labels array.
- Retail summaries group by task before resampling. The no-recovery reference averages 0.7 raised to each trajectory's tool count. Interpret it on clean trajectories only as the probability of no fault under independent 30% faults with fixed calls. It does not model policy changes.

</details>

## Sources

Columbia COMS W4701, Fall 2026, Ansaf Salleb-Aouissi and Adam Lin. I adapted five coding assignments, four conceptual assignments, lectures and my Week 1–10 notes.

<details>
<summary>Course map and references</summary>

| Material | What carries into this study |
| --- | --- |
| Lectures 1–5, Weeks 1–3, conceptual HW1, C1 | PEAS, graph search and consistent lower bounds. Exact distance sampling and capped comparisons extend the puzzle exercise. |
| Lectures 6–9, Weeks 3–5, conceptual HW2–3, C2 | The distinction between a worst-case branch and marginalizing a random variable motivates the two placement rules. CSP and Bayes nets provide context without a separate solver here. |
| Lectures 10–17, Weeks 6–10, conceptual HW3–4, C3 | Holdout evaluation, least squares, nonlinear decision boundaries, softmax and shared visual filters. The linear 2048 fit and image comparison are new experiments. |
| Lecture 18a, Week 10, C4 | Attention, residual paths, shifted targets and sequence generation. Added length extrapolation and gradient checks. |
| Lectures 19–21, Week 10, C5 | Actions require feedback and oversight. A tool can retrieve information or change external state. A revision check illustrates the difference. No RAG benchmark or live deployment is claimed. |
| Lecture 22, slide 11 | Search and learning meet through a learned leaf evaluation. The game and learning objective differ from AlphaGo. |

Further reading: [Attention Is All You Need](https://arxiv.org/abs/1706.03762), [ReAct](https://arxiv.org/abs/2210.03629), [Mastering the game of Go with deep neural networks and tree search](https://doi.org/10.1038/nature16961).

</details>
