-- The same after the first purchase: one row for each week in which the household went shopping, and whether it took the brand again.
COPY (
    WITH first AS (SELECT household, brand, min(week) AS first FROM '{folder}/brand_days.parquet' JOIN chosen USING (brand) GROUP BY ALL HAVING min(week) > {quiet}),
    taken AS (SELECT DISTINCT household, brand, week FROM '{folder}/brand_days.parquet' JOIN chosen USING (brand)),
    trips AS (SELECT household, week, count(DISTINCT day) AS visits, min(day) AS day FROM days GROUP BY ALL),
    rows AS (
        SELECT t.household, f.brand, t.week, t.visits, f.first, k.week IS NOT NULL AS bought,
               coalesce(bool_or(s.display), false) AS display, coalesce(bool_or(s.mailer), false) AS mailer,
               EXISTS (FROM posted p WHERE p.household = t.household AND p.brand = f.brand AND t.day BETWEEN p.begins AND p.ends) AS coupon
        FROM trips t JOIN first f USING (household) LEFT JOIN taken k ON k.household = t.household AND k.brand = f.brand AND k.week = t.week
        JOIN (SELECT DISTINCT household, store, week FROM days) d ON d.household = t.household AND d.week = t.week
        LEFT JOIN shown s ON s.store = d.store AND s.week = d.week AND s.brand = f.brand
        WHERE t.week > f.first
        GROUP BY t.household, f.brand, t.week, t.visits, f.first, k.week, t.day)
    SELECT *, week - coalesce(max(CASE WHEN bought THEN week END) OVER before, first) AS since,  -- weeks since the last purchase
           coalesce(count(CASE WHEN bought THEN 1 END) OVER before, 0) + 1 AS times
    FROM rows WINDOW before AS (PARTITION BY household, brand ORDER BY week ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
    ORDER BY household, brand, week
) TO '{folder}/returns.parquet' (FORMAT parquet, COMPRESSION zstd);
