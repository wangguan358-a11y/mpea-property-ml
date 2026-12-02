-- Quality check: room-temperature reference candidates (view v_reference_candidates).
SELECT target_record_id,
       reference_record_id,
       doi,
       comp_key,
       processing,
       test_type,
       target_temperature,
       reference_temperature,
       target_y,
       reference_y
FROM mpea.v_reference_candidates
ORDER BY target_record_id COLLATE "C", reference_record_id COLLATE "C";
