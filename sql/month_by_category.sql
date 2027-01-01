-- Incidents per day in each calendar month against the category's own average month (100 = average).
WITH m AS (
    SELECT crime_category, month(date) AS month, count(*) * 1.0 / count(DISTINCT date::DATE) AS per_day FROM crime GROUP BY 1, 2
)
SELECT crime_category, month, 100.0 * per_day / avg(per_day) OVER (PARTITION BY crime_category) AS seasonal_index
FROM m ORDER BY 1, 2
