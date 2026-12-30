-- Average incidents per hour of the week. Weekday 0 = Monday.
SELECT isodow(date) - 1 AS weekday, hour(date) AS hour,
       count(*) * 1.0 / count(DISTINCT date::DATE) AS incidents_per_day
FROM crime GROUP BY 1, 2 ORDER BY 1, 2
