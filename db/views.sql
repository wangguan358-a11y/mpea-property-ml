-- Aggregate views for quality checks.
--
-- Placeholders in double braces are filled from the resolved config by mpeaml.db.sql_params:
-- rt_min / rt_max (data.rt_range, closed interval), ys_positive (ys in positive_targets) and
-- reference_match (equality of reference.keys between target t and candidate c).
-- mpeaml.db.pandas_check computes the first three views with pandas; prepare compares them.

-- Per element: compositions, records and references that use it (unused extra elements give 0).
CREATE OR REPLACE VIEW mpea.v_element_usage AS
SELECT e.element,
       count(DISTINCT r.comp_key)  AS n_compositions,
       count(re.record_id)         AS n_records,
       count(DISTINCT r.doi)       AS n_references
FROM mpea.elements AS e
LEFT JOIN mpea.record_elements AS re ON re.element = e.element
LEFT JOIN mpea.records AS r ON r.record_id = re.record_id
GROUP BY e.element;

-- Non-missing values per property x test type x temperature class (rt / non_rt / missing).
CREATE OR REPLACE VIEW mpea.v_property_coverage AS
SELECT p.property,
       r.test_type,
       CASE
           WHEN r.test_temperature IS NULL THEN 'missing'
           WHEN r.test_temperature BETWEEN {{rt_min}} AND {{rt_max}} THEN 'rt'
           ELSE 'non_rt'
       END                         AS temperature_class,
       count(*)                    AS n_records
FROM mpea.records AS r
CROSS JOIN LATERAL (
    VALUES ('hv', r.hv), ('ys', r.ys), ('uts', r.uts), ('elongation', r.elongation), ('e_exp', r.e_exp)
) AS p (property, value)
WHERE p.value IS NOT NULL
GROUP BY p.property, r.test_type, temperature_class;

-- Same composition, processing, test type and temperature but different ys values
-- (across references; NULL keys form their own group, as in GROUP BY).
CREATE OR REPLACE VIEW mpea.v_duplicate_input_keys AS
SELECT comp_key,
       processing,
       test_type,
       test_temperature,
       count(*)              AS n_records,
       count(DISTINCT ys)    AS n_distinct_ys,
       min(ys)               AS ys_min,
       max(ys)               AS ys_max
FROM mpea.records
WHERE comp_key IS NOT NULL AND ys IS NOT NULL
GROUP BY comp_key, processing, test_type, test_temperature
HAVING count(DISTINCT ys) > 1;

-- Candidate room-temperature references for non-room-temperature ys records:
-- equal reference keys (NULL never matches), reference temperature in rt_range with a valid ys,
-- reference != target. Targets need a valid ys and a known temperature outside rt_range.
-- Task-independent: the reference candidate table adds task_id for each task with base reference_rt.
CREATE OR REPLACE VIEW mpea.v_reference_candidates AS
SELECT t.record_id           AS target_record_id,
       c.record_id           AS reference_record_id,
       t.doi,
       t.comp_key,
       t.processing,
       t.test_type,
       t.test_temperature    AS target_temperature,
       c.test_temperature    AS reference_temperature,
       t.ys                  AS target_y,
       c.ys                  AS reference_y
FROM mpea.records AS t
JOIN mpea.records AS c
  ON {{reference_match}}
 AND c.record_id <> t.record_id
WHERE t.composition_valid
  AND c.composition_valid
  AND t.ys IS NOT NULL AND (t.ys > 0 OR NOT {{ys_positive}})
  AND c.ys IS NOT NULL AND (c.ys > 0 OR NOT {{ys_positive}})
  AND t.test_temperature IS NOT NULL
  AND t.test_temperature NOT BETWEEN {{rt_min}} AND {{rt_max}}
  AND c.test_temperature BETWEEN {{rt_min}} AND {{rt_max}};
