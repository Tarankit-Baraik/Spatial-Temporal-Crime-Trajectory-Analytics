-- Share of reports with an arrest and share marked domestic, by category and year.
SELECT year(date) AS year, crime_category, count(*) AS incidents,
       100.0 * avg(arrest::INT) AS arrest_pct, 100.0 * avg(domestic::INT) AS domestic_pct
FROM crime GROUP BY 1, 2 ORDER BY 2, 1
