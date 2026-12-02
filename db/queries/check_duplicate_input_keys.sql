-- Quality check: input keys with several different ys values (view v_duplicate_input_keys).
SELECT comp_key,
       processing,
       test_type,
       test_temperature,
       n_records,
       n_distinct_ys,
       ys_min,
       ys_max
FROM mpea.v_duplicate_input_keys
ORDER BY comp_key COLLATE "C", processing COLLATE "C" NULLS LAST,
         test_type COLLATE "C" NULLS LAST, test_temperature NULLS LAST;
