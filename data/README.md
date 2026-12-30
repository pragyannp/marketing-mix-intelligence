# Where the data comes from

Nothing of the original data is in this repository, only totals and results. To run everything again, get the files and put them into `data/raw/`, or leave them where they are and name the folder in `MIX_DATA`.

| What | Where | Put into | Licence |
|---|---|---|---|
| **Dominick's**, 1989 to 1997: 177 million rows, products in stores and weeks, 28 categories | [James M. Kilts Center for Marketing](https://www.chicagobooth.edu/research/kilts/research-data/dominicks), University of Chicago Booth School of Business: "Movement" and "UPC" files as csv | `dominicks/` | Academic research only, with acknowledgement. The rows may not be passed on, so please get them there |
| Customers in the stores, and the neighbourhoods | The same page, "Customer count" and "Store-level demographics" in Stata's format | `dominicks/`, or the folder named in `MIX_STORES` | As above |
| **The Complete Journey**: one year of 2,469 households, with displays, mailers, coupons and campaigns | R package [`completejourney`](https://github.com/bradleyboehmke/completejourney) (84.51°), folder `data`, and the two large tables that it downloads | `complete_journey/` | CC0 |
| **Lydia Pinkham**, 1907 to 1960: advertising and sales of a vegetable compound, by year | R package [`mAr`](https://cran.r-project.org/package=mAr), file `pinkham.rda` (from Pankratz, 1991) | `pinkham/` | GPL |

- S. Hoch, X. Drèze and M. Purk (1994). *EDLP, Hi-Lo, and margin arithmetic.* Journal of Marketing. They ran the first of these experiments with the chain.
- James M. Kilts Center. *Dominick's Data Manual and Codebook.* It says which rows not to trust, and what the weeks and the store numbers mean.
- A. Pankratz (1991). *Forecasting with Dynamic Regression Models.*

These are three different places and times, and I never mix them. The tills say what a price and a promotion do, the households say what a message does and who comes back, and the tonic says how advertising wears off.

**Not in the data, and put in by me** (all changeable):

- *Which stores were in the experiment, and when.* Found from the prices, see [notebook 2a](../notebooks/2a_explore_the_data.ipynb).
- *Who pays for the discounts.* The files only say what the shop earned. So each result is shown for a maker who pays nothing, a quarter, half, three quarters or everything.
- *The margin of the tonic*, 40, 60 or 80 cents of a dollar, and 5% interest for the plan.
