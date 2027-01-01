-- The 15 most frequent offence types, with arrest and domestic shares and the change from the first to the last year.
WITH span AS (SELECT min(year(date)) AS first_year, max(year(date)) AS last_year FROM crime)
SELECT primary_type, any_value(crime_category) AS crime_category, count(*) AS incidents,
       100.0 * count(*) / sum(count(*)) OVER () AS share_pct,
       100.0 * avg(arrest::INT) AS arrest_pct, 100.0 * avg(domestic::INT) AS domestic_pct,
       100.0 * (count(*) FILTER (WHERE year(date) = last_year) * 1.0
                / nullif(count(*) FILTER (WHERE year(date) = first_year), 0) - 1) AS change_pct
FROM crime, span GROUP BY 1 ORDER BY incidents DESC LIMIT 15
