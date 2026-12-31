-- Monthly incidents per day (month lengths differ) with a trailing 12-month average.
WITH m AS (
    SELECT date_trunc('month', date)::DATE AS month, count(*) * 1.0 / count(DISTINCT date::DATE) AS incidents_per_day
    FROM crime GROUP BY 1
)
SELECT strftime(month, '%Y-%m-%d') AS month, incidents_per_day,
       CASE WHEN row_number() OVER (ORDER BY month) >= 12
            THEN avg(incidents_per_day) OVER (ORDER BY month ROWS 11 PRECEDING) END AS trailing_12m
FROM m ORDER BY month
