-- Cleaning is a list of decisions. Every rule leaves a mark first, and the marks are counted before anything goes.
CREATE OR REPLACE TEMP VIEW raw AS SELECT * FROM '{parquet}';

CREATE OR REPLACE TEMP TABLE usual AS
SELECT upc, (week - 1) // 52 AS year, median(price::DOUBLE / qty) AS usual
FROM raw WHERE ok = 1 AND units > 0 AND price > 0 AND qty > 0 GROUP BY ALL;

CREATE OR REPLACE TEMP VIEW marked AS
SELECT r.*, r.ok <> 1 AS suspect,
       r.ok = 1 AND (r.units <= 0 OR r.price <= 0 OR r.qty <= 0) AS unsold,
       r.ok = 1 AND r.units > 0 AND r.price > 0 AND r.qty > 0
           AND (r.price::DOUBLE / r.qty > {typing_error} * u.usual OR r.price::DOUBLE / r.qty < u.usual / {typing_error}) AS typing_error
FROM raw r LEFT JOIN usual u ON u.upc = r.upc AND u.year = (r.week - 1) // 52;

CREATE OR REPLACE TEMP TABLE log AS
SELECT count(*) AS rows_read, count(*) FILTER (suspect) AS suspect, count(*) FILTER (unsold) AS unsold,
       count(*) FILTER (coalesce(typing_error, false)) AS typing_error,
       count(*) FILTER (NOT suspect AND NOT unsold AND qty > 1) AS bundles,
       count(*) FILTER (NOT suspect AND NOT unsold AND code IS NOT NULL AND code NOT IN ('B', 'C', 'S')) AS unknown_code,
       count(*) FILTER (NOT suspect AND NOT unsold AND abs(profit) >= 100) AS impossible_margin
FROM marked;

-- The rows that stay are written down before any logarithm is taken.
CREATE OR REPLACE TEMP TABLE clean AS
SELECT store, upc, week, (week - 1) // 52 AS year, units, price::DOUBLE / qty AS price, code IS NOT NULL AS deal,
       CASE WHEN abs(profit) < 100 THEN profit END AS profit
FROM marked WHERE NOT suspect AND NOT unsold AND NOT coalesce(typing_error, false);
