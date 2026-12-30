-- The purchases of 2,469 households in one year, with what was advertised in their shop that week.
CREATE OR REPLACE TEMP VIEW bought AS
SELECT t.household_id AS household, t.store_id AS store, t.product_id AS product, t.week,
       floor(t.transaction_timestamp / 86400)::INT AS day, t.basket_id AS basket, t.quantity, t.sales_value AS paid,
       t.retail_disc > 0 AS cut, t.coupon_disc > 0 AS coupon,
       p.product_category || ' | ' || p.manufacturer_id AS brand
FROM '{folder}/transactions.parquet' t JOIN '{folder}/products.parquet' p USING (product_id)
WHERE t.sales_value > 0 AND t.quantity > 0 AND p.brand = 'National' AND p.product_category IS NOT NULL
  AND p.department IN ('GROCERY', 'DRUG GM', 'MEAT-PCKGD');

-- One row for each household, brand and day. A brand is one maker in one product category.
COPY (
    SELECT b.household, b.brand, b.day, min(b.week) AS week, sum(b.paid) AS paid, bool_or(b.cut) AS cut, bool_or(b.coupon) AS coupon,
           -- asked with EXISTS and not with a join: some products stand twice in the advertising table, and a join would count their money twice
           bool_or(EXISTS (FROM '{folder}/promotions.parquet' a WHERE a.product_id = b.product AND a.store_id = b.store AND a.week = b.week AND a.display_location <> '0')) AS display,
           bool_or(EXISTS (FROM '{folder}/promotions.parquet' a WHERE a.product_id = b.product AND a.store_id = b.store AND a.week = b.week AND a.mailer_location <> '0')) AS mailer
    FROM bought b
    GROUP BY b.household, b.brand, b.day ORDER BY b.household, b.brand, b.day
) TO '{folder}/brand_days.parquet' (FORMAT parquet, COMPRESSION zstd);
