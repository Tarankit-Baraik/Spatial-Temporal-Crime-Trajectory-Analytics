-- Average position of reported crime per year, citywide and by category. Needs coordinates, which 1 to 3% of records lack.
SELECT year(date) AS year, coalesce(crime_category, 'ALL') AS crime_category,
       avg(latitude) AS latitude, avg(longitude) AS longitude, count(latitude) AS located
FROM crime WHERE latitude IS NOT NULL
GROUP BY GROUPING SETS ((year(date), crime_category), (year(date))) ORDER BY 2, 1
