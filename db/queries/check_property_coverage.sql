-- Quality check: property coverage by test type and temperature class (view v_property_coverage).
SELECT property,
       test_type,
       temperature_class,
       n_records
FROM mpea.v_property_coverage
ORDER BY property COLLATE "C", test_type COLLATE "C" NULLS LAST, temperature_class COLLATE "C";
