-- The 15 most frequent kinds of place, with the offence reported most often there.
SELECT location_description AS place, count(*) AS incidents,
       100.0 * count(*) / (SELECT count(*) FROM crime) AS share_pct, mode(primary_type) AS top_offence
FROM crime WHERE location_description IS NOT NULL GROUP BY 1 ORDER BY incidents DESC LIMIT 15
