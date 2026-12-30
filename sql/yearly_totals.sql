-- Citywide incidents per year with year-over-year change.
WITH y AS (
    SELECT year(date) AS year, count(*) AS incidents, avg(arrest::INT) AS arrest_rate, avg(domestic::INT) AS domestic_rate
    FROM crime GROUP BY 1
)
SELECT year, incidents, arrest_rate, domestic_rate,
       100.0 * (incidents - lag(incidents) OVER (ORDER BY year)) / lag(incidents) OVER (ORDER BY year) AS yoy_pct
FROM y ORDER BY year
