-- How much busier the 1st of the month is than other days, by category.
WITH per_day AS (
    SELECT crime_category, date::DATE AS day, count(*) AS incidents FROM crime GROUP BY 1, 2
)
SELECT crime_category,
       avg(incidents) FILTER (WHERE day(day) = 1) AS first_of_month,
       avg(incidents) FILTER (WHERE day(day) > 1) AS other_days,
       100.0 * (avg(incidents) FILTER (WHERE day(day) = 1) / avg(incidents) FILTER (WHERE day(day) > 1) - 1) AS uplift_pct
FROM per_day GROUP BY 1 ORDER BY uplift_pct DESC
