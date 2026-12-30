-- Ten busiest community areas per year, with their rank in the year before.
WITH ranked AS (
    SELECT year(date) AS year, community_area, count(*) AS incidents,
           rank() OVER (PARTITION BY year(date) ORDER BY count(*) DESC) AS area_rank
    FROM crime GROUP BY 1, 2
)
SELECT year, community_area, incidents, area_rank,
       lag(area_rank) OVER (PARTITION BY community_area ORDER BY year) AS previous_rank
FROM ranked QUALIFY area_rank <= 10 ORDER BY year, area_rank
