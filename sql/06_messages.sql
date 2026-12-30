-- What a household could have met of a brand it had never bought: one row for each household, brand and week in which it went shopping.
COPY (
    WITH first AS (SELECT household, brand, min(week) AS first FROM '{folder}/brand_days.parquet' JOIN chosen USING (brand) GROUP BY ALL),
    habit AS (  -- how often the household bought the category from anybody in the quiet weeks
        SELECT t.household_id AS household, b.category, count(DISTINCT t.basket_id) AS habit
        FROM '{folder}/transactions.parquet' t JOIN '{folder}/products.parquet' p USING (product_id) JOIN (SELECT DISTINCT category FROM chosen) b ON b.category = p.product_category
        WHERE t.week <= {quiet} GROUP BY ALL),
    trips AS (SELECT household, week, count(DISTINCT day) AS visits, min(day) AS day FROM days GROUP BY ALL)
    SELECT t.household, c.brand, t.week, t.visits, coalesce(h.habit, 0) AS habit, coalesce(f.first = t.week, false) AS bought,
           coalesce(t.week > f.first, false) AS afterwards,  -- a few weeks more, only for the placebo: what is shown next week can't have worked yet
           coalesce(bool_or(s.display), false) AS display, coalesce(bool_or(s.mailer), false) AS mailer,
           EXISTS (FROM posted p WHERE p.household = t.household AND p.brand = c.brand AND t.day BETWEEN p.begins AND p.ends) AS coupon
    FROM trips t CROSS JOIN chosen c LEFT JOIN first f ON f.household = t.household AND f.brand = c.brand
    LEFT JOIN habit h ON h.household = t.household AND h.category = c.category
    JOIN (SELECT DISTINCT household, store, week FROM days) d ON d.household = t.household AND d.week = t.week
    LEFT JOIN shown s ON s.store = d.store AND s.week = d.week AND s.brand = c.brand
    WHERE t.week > {quiet} AND t.week <= coalesce(f.first, 99) + 4 AND coalesce(f.first, 99) > {quiet}
    GROUP BY t.household, c.brand, t.week, t.visits, h.habit, f.first, t.day ORDER BY t.household, c.brand, t.week
) TO '{folder}/messages.parquet' (FORMAT parquet, COMPRESSION zstd);
