-- Table record_elements for `prepare --source postgres` (column order = mpeaml.normalize.TABLES).
-- COLLATE "C" sorts by code point, the same order as Python's sorted().
SELECT record_id,
       element,
       amount_raw,
       fraction
FROM mpea.record_elements
ORDER BY record_id COLLATE "C", element COLLATE "C";
