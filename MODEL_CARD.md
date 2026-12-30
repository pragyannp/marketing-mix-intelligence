# Model card

**What it does.** For a category in a supermarket it says what a small change of the everyday price, or a promotion of a certain strength, does to the volume and the margin of a week. Always with a range, and always with the note where the number comes from.

**What it is.** A hierarchical Bayesian marketing mix model with 26 categories. Each has a wandering level, seasons, a price effect, a bend of the history, and a promotion curve that can flatten and has a dip afterwards. 4,000 draws, largest R-hat 1.01, none diverged. The web service carries 1,000 of them (`model/mix.npz`). All settings are in `src/marketing_mix/settings.py` and `src/marketing_mix/mix.py`.

**What it learnt from.**

- 5,729 weeks of 26 categories from the tills of 81 stores in Chicago (Dominick's Finer Foods, 1991 to 1996), each week as the average of the whole chain. The weeks of the experiment are among them. When they are left out, the model misses the hidden tests by the same 3.2 points and holds 20 of 23 of them, so they didn't give anything away (`reports/mix_without_the_weeks.csv`).
- A price experiment in 23 of these categories, about 40 weeks in 1993. This is the only place it learns from what a *price* does.

**What it may never do**

- answer for a price step beyond 10%. Nobody tested one.
- answer for a category that is sold at a loss, where a margin in percent means nothing.
- see a person. The service has no field for one.

**How well it does**

| | The model | To compare |
|---|---|---|
| Margin in the experiment, in categories whose test was hidden | misses by **3.2 points** | the best ordinary regression 4.5, the usual one 12.6 to 14.9, *"nobody reacts" 3.2* |
| Its 90% range contains the hidden test | 20 of 23 | |
| Weekly volume in a year it hadn't seen | error **0.183** (in logs) | the best simple curve 0.175, the same week a year ago 0.268 |
| Its 90% range in that year | holds in 91% of the weeks, 92% after stretching | |

So for the price alone it's no better than the mean of the other tests. It's here for everything around the price.

**What is an effect and what is an association.** The price effect comes from an experiment. The promotion curves don't: the shop chose its promotion weeks itself, often when demand was high anyway. The service says so in each answer.

**What is assumed, since the data doesn't say it.** The groups of the experiment were found from the prices, because the files don't name them. The noise has wide tails (Student's t with 4 degrees of freedom). A price effect is the same for a rise and for a fall.

**Where it's weak.** Single weeks explode in the freezer (error 0.371 for frozen entrees) and at the tuna (0.320), and there a range is all one gets. Cigarettes and shampoo are missing, their records are too short. For beer and canned soup the last year can't be judged, half of their products are missing from the records.

**Don't use it for**

- another shop without a test of its own. These are supermarkets in Chicago before anybody compared prices on a telephone.
- "simply raise all prices". The test ran for forty weeks. In the year after it, at equal prices again, the stores that had been dearer sold 6% less than the others. One deal in twenty shows this by luck, so nobody knows, and the model doesn't know either.
- saying who bought because of a message. That's a different part of the project, with different data.

**When to stop trusting it.** When the alarm rings (a category sells a quarter more or fewer products than usual, three weeks in a row), when it's older than a quarter of a year (the error grows from 0.160 in the first month to 0.192 in the second half of a year), or when prices leave the range that was ever tried.

**The data** may be used for academic research only. Courtesy of the James M. Kilts Center for Marketing, University of Chicago Booth School of Business.
