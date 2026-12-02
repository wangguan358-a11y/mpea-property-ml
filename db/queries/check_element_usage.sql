-- Quality check: element usage (view v_element_usage).
SELECT element,
       n_compositions,
       n_records,
       n_references
FROM mpea.v_element_usage
ORDER BY element COLLATE "C";
