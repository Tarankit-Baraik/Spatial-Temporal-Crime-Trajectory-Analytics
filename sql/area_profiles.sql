-- One row per community area. The peak hour skips hour 0 and times on the exact hour, where unknown times pile up.
SELECT community_area, mode(primary_type) AS top_offence, mode(hour(date)) FILTER (WHERE hour(date) > 0 AND minute(date) > 0) AS peak_hour,
       mode(location_description) AS top_place,
       100.0 * avg((crime_category = 'VIOLENT')::INT) AS violent_pct, 100.0 * avg((crime_category = 'PROPERTY')::INT) AS property_pct,
       100.0 * avg(arrest::INT) AS arrest_pct, 100.0 * avg(domestic::INT) AS domestic_pct
FROM crime GROUP BY 1 ORDER BY 1
