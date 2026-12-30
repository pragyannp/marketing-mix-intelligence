# Marketing mix intelligence

**Which half of the marketing works?**

There's an old joke in the trade: half of the money spent on marketing is wasted, and nobody knows which half. Usually a marketing mix model is asked to find out. It looks at a few years of prices, promotions and sales, and tells you what each of them did. Yet a shop never changes a price for no reason, and the model can't see the reason. The interesting question becomes: how much of what it tells you is true, and could one find out?

One can, because in 1993 a chain of supermarkets in Chicago did something wonderful. For forty weeks it charged different everyday prices for the same goods in different stores, just to see what would happen. My answer is a **Bayesian marketing mix model that has read this experiment**. It learns in 23 categories how far the history bends the truth, and takes this bend out everywhere, also in categories that nobody has ever tested.

![What the history says and what the test says](reports/figures/00_the_centre.png)

*In a hurry? Read [what the centre adds](#what-the-centre-adds), then [what I would tell the category manager](#what-i-would-tell-the-category-manager). The coupons can wait. They've been waiting in your drawer for months anyway :)*

## What the centre adds

Every model in this table promises what the margin will do when prices change by exactly as much as they did in the experiment. Then I open the tills. No model has seen the test of the category it speaks about, 22 categories in three groups of stores.

| Who promises | 1% dearer changes the volume by | Misses the real margin by |
|---|---|---|
| Ordinary model, one series for the whole chain | −2.7% | 14.9 points |
| Ordinary model, store by store | −2.4% | 12.6 points |
| Everyday prices kept apart from promotions | −0.9% | 5.8 points |
| The same, and every week for itself | −0.8% | 4.5 points |
| **The model that has read the other tests** | **−0.2%** | **3.2 points** |
| *The mean of the other tests, without any model* | −0.2% | 3.2 points |
| *Somebody who says that nobody reacts at all* | 0 | 3.2 points |

![The race](reports/figures/01_the_race.png)

- **The usual model is wrong by a factor of ten.** It has nearly five years of history from 82 stores, and its errors are tiny. They are errors about a different question: what happened *together* with high prices, and what happened *because of* them.
- **The best ordinary model is much better than the simplest, and it still misses by more** (1.3 points, 95% range 0.6 to 2.1).
- **The credit belongs to the experiment.** Look at the last two lines. Whoever takes the mean of the other tests, or simply says "nobody reacts", is just as good as my model. I find this the most useful result of the whole project: a test in *other* categories tells you more about your product than nearly five years of its own sales. (Asked for the volume alone, the model is closer than "nobody reacts", 1.8 points against 2.6. But this is the same −0.2 again, which one deal in ten shows by luck, so I don't hang a medal on it.)
- **What the model adds** is everything around the price. It forecasts each week, knows the promotions and the weeks after them, and gives ranges that hold: a 90% range holds in 91% of the weeks of a year it hadn't seen.

## The model in equations

**The marketing mix.** The log volume $y$ of a category $c$ in week $t$ is a level that wanders from quarter to quarter, the seasons, the everyday price $p$, the promotion $x$ of this week, and those of the last four weeks $\bar x$.

```math
y_{ct}=\ell_{ct}+s_c(t)+(\beta_c+\delta_c)\,p_{ct}+\lambda_c\,\frac{1-e^{-x_{ct}/\kappa_c}}{1-e^{-1/\kappa_c}}+\gamma_c\,\bar x_{ct}+\varepsilon_{ct}
```

**The centre.** Two numbers stand in front of the price. $\beta_c$ is what a price really does, and $\delta_c$ is the bend, which is everything that brings high prices and low sales together without one being the reason of the other. The history only shows their sum. The experiment shows $\beta_c$ alone, with its error $\sigma_c$ and an error $u$ that all categories share, since they were tested in the same stores.

```math
\hat\beta^{\,\text{test}}_c\sim\mathcal N(\beta_c+u,\ \sigma_c^2),\qquad \beta_c\sim\mathcal N(\mu_\beta,\tau_\beta^2),\qquad \delta_c\sim\mathcal N(\mu_\delta,\tau_\delta^2)
```

So a category without a test borrows both from the others: how prices work, and how much a history lies.

**The experiment itself.** Store $i$, week $t$. Every store has a level and a trend of its own, every week too. The price is explained only by the group a store was in (instrumental variables), and errors are counted by store.

```math
y_{it}=a_i+b_t+c_i\,t+\beta\,p_{it}+e_{it}
```

**From a reaction to money.** With a margin of $m$ in a dollar and a price step $\Delta$ (in logs), the margin changes by the first expression, and a small step up is worth it whenever the second one holds.

```math
\frac{e^{\beta\Delta}\big(e^{\Delta}-(1-m)\big)}{m}-1,\qquad\qquad \beta>-\frac1m
```

## Results

### What a price really does

- **1% more on the price loses 0.21% of the volume** (error 0.10), over 23 categories. Shoppers hardly look up from their trolley.
- **I can't even say for sure that it isn't zero.** When the stores are dealt into groups by chance, one deal in ten looks as strong. What the test rules out is the −2.7 of the ordinary model.
- **Nobody ran away.** The dearer stores had rather more customers than fewer (+0.12% for each percent of price, error 0.09).
- **The margin followed the price in 22 of 22 categories**, 3.8% for each percent.
- **And still I wouldn't simply raise the prices.** In the year after the test all prices were equal again, and the stores that had been dearer sold 6% less than those that were left alone. One deal in twenty shows this by luck, and I only looked for it after I had seen the picture. So it may be luck. Or people learn slowly where it's dear, and forget it just as slowly.

![Prices, volume and margin week by week](reports/figures/07_event_study.png)

### Promotions

A strong promotion week lifts the volume by 22% in the middle category, from 6% (painkillers) to 73% (frozen entrees). In 25 of 26 categories people buy less in the four weeks after it, because the cupboard at home is full. And the till tells the rest of the story: **the margin falls in 23 of 25 categories**. In a strong week in all of them it would be 16% lower than usual.

The discount is larger than it looks. The mean price tag of canned soup falls by 2.5% in such a week, and what people really pay falls by 6.6%, since they reach for exactly the cans that are cheaper. (My first version overlooked this, and promotions seemed to earn money. The tills disagreed.) So a promotion is an advertisement that is paid from the margin. In the middle category the maker of the goods has to pay back **57%** of the discount before the shop earns anything.

![Sales up, margin down](reports/figures/16_who_pays.png)

### Attribution, and what a message really adds

2,469 households, 40 brands, 23,885 first purchases. Six rules of attribution share out the credit among the messages before them.

| | Credit, depending on the rule | Really added | Placebo |
|---|---|---|---|
| Shelf display | 38% to 87% | +13% first purchases (±3.5) | next week's display "adds" 5.5% |
| Weekly mailer | 9% to 56% | +12% (±19) | clean |
| Coupon by post | 5% to 22% | +1% (±6) | fails |

The display works, by 6% to 13% (the lower end takes the placebo off). For the mailer nobody can tell, and for the coupon I claim nothing. The rules differ by more than a factor of two because they answer a question nobody asked. In an invented shop, a letter that does nothing at all gets nearly half of the credit from most rules, only because it's sent to the best customers.

The same trap is in the real data. Households that got a campaign by post spend 50 dollars a week, the others 9. Before the letter! Compared with households whose letter came later, the campaign brought +0.4 dollars a week (95%: −4.2 to +4.3).

![Credit and effect](reports/figures/18_credit.png)

### How customers come into a brand, how long they stay, and what they're worth

- **Coming in.** A display brings 2.6 more first purchases for 1,000 households that didn't know the brand, on top of the usual 19 (1.2 more if the placebo is taken off).
- **Coming back.** One in three buys the brand a second time within half a year. Those who came in by a message come back a little *less* than others with the same brand (1 to 3 points). A message brings the curious along with the convinced.
- **Staying.** A model with four numbers (BG/NBD) promises 0.54 later purchases for each household and brand, and 0.51 came. A table of similar cases is just as good, but it can't look further ahead or say who has probably left.
- **Worth.** Somebody new buys the brand twice in half a year, for 6.70 dollars in all (Gamma-Gamma). So a display brings 17 dollars of sales for 1,000 households that are new to the brand, and 14 for 1,000 that know it already. Now you know what the end of an aisle may cost.

![Coming in and coming back](reports/figures/19_survival.png)

### Vidale and Wolfe, and a vegetable tonic

How does advertising wear off when there's nothing but advertising? For this I left the supermarket and took 54 years of Lydia Pinkham's vegetable compound, which was sold by advertisements alone.

```math
\frac{dS}{dt}=r\,A\Big(1-\frac SM\Big)-\lambda S
```

Without advertising the sales lose 18% a year. The equation of 1957 forecasts as well as a straight line with carry-over (both miss by 135 thousand dollars a year, "the same as last year" by 150), and its ceiling $M$ can't be found in this data at all. What it can do is plan. Solved as optimal control, it asks for one strong first year and then for a steady budget that replaces those who leave.

![The tonic](reports/figures/22_tonic.png)

### What I would tell the category manager

1. **Don't read a price effect off your sales history.** Not even off a very good model of it. If you remember one thing from this page, then please this one.
2. **Compare it with the right number.** The textbook lowers a price when 1% loses more than 1% of the sales. A shop lives on its margin, so the cut lies at one divided by the margin, about −4 for a category that keeps 25 cents of a dollar. With the textbook's cut the simplest model decides wrongly in 19 of 22 categories, with the right one in 3.
3. **Ask the maker for 57% of the discount**, or skip the promotion where nothing comes back.
4. **Move the discounts to where they do something.** The same 471,000 dollars a week in other places (frozen entrees, cheese, soup, grooming) would leave 74,000 dollars more margin (90%: 60,000 to 88,000). This is calculated on associations, so let half of the stores try it first. And the other half of the truth: as long as the makers pay nothing, both plans leave less than a shop without any promotion, today's by 259,000 dollars a week and the new one by 184,000. Today's plan pays once the makers carry 55% of the discounts, the new one from 39% on. I count only the category itself. Whoever comes for the soup and leaves with a full trolley isn't in this sum.
5. **Test the prices.** 84 stores, two groups by chance, prices 10% apart, 16 weeks, and then half a year of watching whether anybody quietly leaves. The last part is the one that everybody skips.

![The same budget in other places](reports/figures/17_new_budget.png)

## The modelling process

| Step | What I decided | Where |
|---|---|---|
| Problem, metric and baseline | A manager moves prices, promotions and messages. The judge is the margin in the till, the baseline is "nobody reacts", for forecasts the same week a year ago | 1 |
| Data cleaning | 177 million rows, 9 rules in [`reports/cleaning_log.csv`](reports/cleaning_log.csv). Whole weeks turned out to be copies of others, and beer lost half of its products overnight | 2a |
| Exploratory data analysis | Everyday prices move by half a percent a week, volumes by a tenth. And there was an experiment | 2a |
| Splitting the data | For forecasts time is hidden (four folds and a last year), for prices the test of a whole category | 2b |
| Feature engineering | Price index with fixed weights, promotions in strong weeks, seasons, the last four weeks. Each group taken out once | 2b |
| Pipeline | `python -m marketing_mix all`, from the zip files to the evals | 2b |
| Identifying the effect | Instrumental variables, local projections (difference-in-differences week by week), 999 shuffles, four placebos, balance of the groups | 3 |
| Model selection | Five curves, boosted trees and the central model in one race | 4a |
| Cross-validation and hyperparameter tuning | 1,216 settings on four folds that go forward in time. The one that matters is the memory: a week counts half after half a year | 4a |
| Model calibration | 90% ranges hold in 91% of the unseen weeks, and for 20 of 23 hidden tests | 4a |
| A look behind the curtain | The model's history contains the averages of the whole chain from the forty weeks of the test. Could they have given the hidden tests away? Without these weeks it misses by the same 3.2 points (`python -m marketing_mix strict`) | `reports/` |
| Threshold calibration | From which reaction on should a price fall? One divided by the margin, checked against the experiment | 4a |
| Evaluation on unseen data | The margin in the experiment, and one closed year | 4a |
| Explaining the model | Response curves, attribution, survival, customer lifetime value | 4b |
| Deployment and monitoring | A web service, 13 evals, an alarm, and the plan of the next test | 5 |

## How far one can trust it

**The evals.** They run after every change. I set their limits when I knew the first results, so they guard against breaking something later, and they don't prove that the first version was good.

| About | Question | Result | Has to be | Passed |
|---|---|---|---|---|
| The price effect | Miss of the margin in the experiment, against the best ordinary regression | 0.70 | at most 0.85 | yes |
| The price effect | How often the 90% range holds for a category whose own test was hidden | 0.87 | at least 0.85 | yes |
| The price effect | Placebo: categories that weren't in the experiment, in standard errors | 1.32 | at most 2 | yes |
| The price effect | Placebo: the same prices, pretended for other weeks, in standard errors | 1.03 | at most 2 | yes |
| The weekly forecast | Error in the unseen year, against the same week a year ago | 0.66 | at most 0.8 | yes |
| The weekly forecast | How often the calibrated 90% range holds in the unseen year | 0.92 | at least 0.85 | yes |
| The sampler | Largest R-hat | 1.01 | at most 1.02 | yes |
| The sampler | Draws that diverged | 0 | at most 0 | yes |
| The households | Later purchases, promised against real | 0.07 | at most 0.1 | yes |
| The households | Later dollars, promised against real | 0.02 | at most 0.1 | yes |
| The households | A display still shows an effect after its placebo is taken off (in points) | 0.11 | at least 0 | yes |
| The alarm | Weeks until it notices that half the beer has gone (week 318) | 2 | at most 4 | yes |
| The alarm | Alarms in a year, over all 28 categories | 3.18 | at most 5 | yes |

**The placebos** are quiet, and one of them deserves a second look: in categories that were *not* in the experiment the volume moved a little in the same direction (−0.17, error 0.13). It may be luck, or a part of the −0.21 belongs to the store as a whole.

**The alarm** counts how many different products a category sells. It rang two weeks after half the beer had vanished from the records, and 12 times in under four years over all 28 categories.

## Ideas from the literature, and what they did here

| Idea | From | What it did here |
|---|---|---|
| Teach a marketing mix model with experiments | Wurm, Price and Liu (2024) | The centre. My step on top is to learn the bend itself, for categories without a test |
| Everyday prices, tested in real stores | Hoch, Drèze and Purk (1994) | Their finding that shoppers hardly react shows up again |
| Local projections with clean controls | Jordà (2005); Dube and others (2025) | The path of the experiment, and a campaign that brought nothing one could show |
| Adstock and saturation | Nerlove and Arrow (1962); Jin and others (2017) | No carry-over for promotions, a dip instead. Most curves are nearly straight |
| Sales response to advertising | Vidale and Wolfe (1957) | Forecasts like a straight line. The ceiling can't be found |
| Markov chains and Shapley values for attribution | Anderl and others (2016); Shapley (1953) | Give a useless letter as much credit as the simple rules do |
| Counting customers who never say goodbye | Fader, Hardie and Lee (2005); Fader and Hardie (2013) | 0.54 promised, 0.51 came. A table of similar cases is as good |

## The notebooks

| Notebook | What happens |
|---|---|
| [1 Frame the decision](notebooks/1_frame_the_decision.ipynb) | Who decides, what a mistake costs, and who has to be beaten |
| [2a Explore the data](notebooks/2a_explore_the_data.ipynb) | Data cleaning with its log, exploratory analysis, and how I found the experiment |
| [2b Write the structure](notebooks/2b_write_the_structure.ipynb) | Splits, features, pipeline, and all models in equations |
| [3 Identify the effect](notebooks/3_identify_the_effect.ipynb) | The experiment, its placebos, the first campaign, and attribution on an invented shop |
| [4a Train, tune and examine](notebooks/4a_train_tune_and_examine.ipynb) | The race, the search, calibration, the threshold, the exam |
| [4b Explain the model](notebooks/4b_explain_the_model.ipynb) | Response curves, attribution, survival, customer lifetime value, Vidale and Wolfe |
| [5 Decide and watch](notebooks/5_decide_and_watch.ipynb) | Prices, promotions, the budget, the service, the alarm, the next test |

## How it is built

![From the tills to a tested price](reports/figures/0_how_it_is_built.png)

| Where | What |
|---|---|
| `src/marketing_mix/` | `data`, `experiment`, `ordinary` (the usual regressions), `mix` (the centre), `forms` (the race), `decide`, `households`, `attribution`, `customers`, `pinkham`, `monitor`, `ab_test`, `evals`, `api` |
| `sql/` | Cleaning in DuckDB, one rule after the other |
| `model/mix.npz` | 1,000 draws of the trained model. The web service needs nothing else |
| `tests/` | A chain of shops that doesn't exist, whose truth is known. The ordinary regression falls for it, the model doesn't |

## Run it

You need Python 3.11 or newer.

```bash
pip install -r requirements.txt && pip install --no-deps -e .
pytest                                          # invented shops, no data needed
python -m marketing_mix serve                   # the web service, on http://127.0.0.1:8000/docs

export MIX_DATA=path/to/the/files               # where to get them: data/README.md
python -m marketing_mix all                     # read, measure, fit, examine: under an hour on a laptop
```

There is a `Dockerfile` too, with the commands at its top. The original data isn't in this repository. Where it comes from stands in [data/README.md](data/README.md).

## What is still concealed

- **Whether shoppers remember.** The test ran for forty weeks, and the −0.2 is what happened in them. The 6% that the dearer stores lost in the year after it aren't in my model, because I can't tell them from luck.
- **The rival across the street.** Nobody recorded what the other supermarkets charged.
- **The rest of the trolley.** Somebody who comes for cheap cola may leave with a cake. I count only the margin of the category itself, so promotions may be better than they look here.
- **Whether promotions would work the same if chance had chosen the weeks.** The shop chose them. Only the prices were tested.
- **Which stores were in the test.** The files don't say, so I found the groups from the prices.
- **Your shop.** This is Chicago between 1989 and 1997, long before anybody compared prices on a telephone in front of the shelf. The method travels better than the numbers.

## Credits

Begun in 2024 as a marketing project at TU Munich, and rebuilt from the ground up. The tills were opened to researchers by Dominick's Finer Foods and the James M. Kilts Center for Marketing, University of Chicago Booth School of Business. The households come from 84.51° (*The Complete Journey*, R package by B. Boehmke and S. Mortimer), the tonic from A. Pankratz (1991) by way of the R package *mAr*. Thank you! Typeface: Archivo, SIL Open Font License. Edits assisted by AI.

**References**

- Anderl, E., Becker, I., von Wangenheim, F. and Schumann, J. (2016). Mapping the customer journey: lessons learned from graph-based online attribution modeling. *International Journal of Research in Marketing*.
- Dube, A., Girardi, D., Jordà, Ò. and Taylor, A. (2025). A local projections approach to difference-in-differences. *Journal of Applied Econometrics*.
- Fader, P. and Hardie, B. (2013). The Gamma-Gamma model of monetary value.
- Fader, P., Hardie, B. and Lee, K. L. (2005). "Counting your customers" the easy way: an alternative to the Pareto/NBD model. *Marketing Science*.
- Hoch, S., Drèze, X. and Purk, M. (1994). EDLP, Hi-Lo, and margin arithmetic. *Journal of Marketing*.
- Jin, Y., Wang, Y., Sun, Y., Chan, D. and Koehler, J. (2017). Bayesian methods for media mix modeling with carryover and shape effects.
- Jordà, Ò. (2005). Estimation and inference of impulse responses by local projections. *American Economic Review*.
- Kaplan, E. and Meier, P. (1958). Nonparametric estimation from incomplete observations. *Journal of the American Statistical Association*.
- Nerlove, M. and Arrow, K. (1962). Optimal advertising policy under dynamic conditions. *Economica*.
- Pankratz, A. (1991). *Forecasting with Dynamic Regression Models*.
- Shapley, L. (1953). A value for n-person games. *Contributions to the Theory of Games*.
- Vidale, M. and Wolfe, H. (1957). An operations-research study of sales response to advertising. *Operations Research*.
- Wurm, M., Price, B. and Liu, Y. (2024). Media mix model calibration with Bayesian priors.
