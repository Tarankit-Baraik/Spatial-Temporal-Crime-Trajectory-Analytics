-- How each category spreads over the day. Shares add up to 100 within a category.
SELECT crime_category, hour(date) AS hour,
       100.0 * count(*) / sum(count(*)) OVER (PARTITION BY crime_category) AS share_pct
FROM crime GROUP BY 1, 2 ORDER BY 1, 2
