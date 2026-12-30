-- The forty brands that are looked at, and what was shown, mailed and posted for them.
CREATE OR REPLACE TEMP TABLE days AS
SELECT household_id AS household, store_id AS store, week, floor(transaction_timestamp / 86400)::INT AS day FROM '{folder}/transactions.parquet' GROUP BY ALL;

CREATE OR REPLACE TEMP TABLE brands AS
SELECT product_id AS product, product_category || ' | ' || manufacturer_id AS brand, product_category AS category
FROM '{folder}/products.parquet' WHERE brand = 'National' AND product_category IS NOT NULL AND department IN ('GROCERY', 'DRUG GM', 'MEAT-PCKGD');

CREATE OR REPLACE TEMP TABLE chosen AS  -- the brands that most households tried for the first time in the year
SELECT brand, any_value(category) AS category FROM (SELECT household, brand, min(week) AS first FROM '{folder}/brand_days.parquet' GROUP BY ALL)
JOIN brands USING (brand) WHERE first > {quiet} GROUP BY brand ORDER BY count(DISTINCT household) DESC, brand LIMIT {brands};

CREATE OR REPLACE TEMP TABLE shown AS  -- the shelf displays and the mailer pages of these brands, by shop and week
SELECT a.store_id AS store, a.week, b.brand, bool_or(a.display_location <> '0') AS display, bool_or(a.mailer_location <> '0') AS mailer
FROM '{folder}/promotions.parquet' a JOIN brands b ON b.product = a.product_id JOIN chosen USING (brand) GROUP BY ALL;

CREATE OR REPLACE TEMP TABLE posted AS  -- the coupons that came by mail, for as long as they were valid
SELECT DISTINCT c.household_id AS household, b.brand, d.start_date AS begins, d.end_date AS ends
FROM '{folder}/campaigns.parquet' c JOIN '{folder}/campaign_descriptions.parquet' d ON d.campaign_id::BIGINT = c.campaign_id
JOIN '{folder}/coupons.parquet' k ON k.campaign_id = c.campaign_id JOIN brands b ON b.product = k.product_id JOIN chosen USING (brand);
