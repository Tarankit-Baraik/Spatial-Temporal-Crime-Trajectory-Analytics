-- Category mix per year. Shares add up to 100 within a year.
SELECT year(date) AS year, crime_category, count(*) AS incidents,
       100.0 * count(*) / sum(count(*)) OVER (PARTITION BY year(date)) AS share_pct
FROM crime GROUP BY 1, 2 ORDER BY 1, 3 DESC
