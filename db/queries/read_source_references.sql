-- Table source_references for `prepare --source postgres` (column order = mpeaml.normalize.TABLES).
-- COLLATE "C" sorts by code point, the same order as Python's sorted().
SELECT doi,
       ref_id,
       year,
       title
FROM mpea.source_references
ORDER BY doi COLLATE "C";
