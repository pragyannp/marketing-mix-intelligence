-- One row for each store and week. A product weighs the same in every store and in every week of a year. With the weights of the
-- week itself, a week in which people buy the cheaper brand looks like a week of lower prices, and a price effect appears from nothing.
CREATE OR REPLACE TEMP TABLE everyday AS SELECT upc, avg(price) AS base FROM clean WHERE NOT deal GROUP BY upc;

CREATE OR REPLACE TEMP TABLE weights AS
SELECT upc, year, sum(units * price) AS weight FROM clean GROUP BY ALL HAVING count(DISTINCT week) >= {weeks_to_count};

CREATE OR REPLACE TEMP TABLE middle AS
SELECT upc, week, median(ln(price)) AS middle FROM clean WHERE NOT deal GROUP BY ALL HAVING count(*) > {stores_to_compare};

COPY (
    SELECT '{category}' AS category, c.store, c.week,
           sum(c.units * e.base) AS volume,                       -- what was sold, counted at prices that never change
           sum(c.units * c.price) AS sales,
           sum(c.units * c.price * c.profit / 100) AS margin,
           count(*) AS items,
           sum(w.weight * ln(c.price / e.base)) FILTER (NOT c.deal) / nullif(sum(w.weight) FILTER (NOT c.deal), 0) AS everyday,
           -- a week without any deal has a depth of zero, and not an empty one
           coalesce(sum(w.weight * greatest(ln(e.base / c.price), 0)) FILTER (c.deal), 0) / sum(w.weight) AS depth,
           coalesce(sum(w.weight) FILTER (c.deal), 0) / sum(w.weight) AS on_deal,
           sum(sqrt(c.units) * (ln(c.price) - m.middle)) FILTER (NOT c.deal AND m.middle IS NOT NULL)
               / nullif(sum(sqrt(c.units)) FILTER (NOT c.deal AND m.middle IS NOT NULL), 0) AS against_others
    FROM clean c JOIN everyday e USING (upc) LEFT JOIN weights w USING (upc, year) LEFT JOIN middle m USING (upc, week)
    GROUP BY c.store, c.week ORDER BY c.store, c.week
) TO '{weeks}' (FORMAT parquet, COMPRESSION zstd);
