-- One category, from the text file of the university into a small file with the right types. Nothing is left out here.
COPY (
    SELECT STORE::SMALLINT AS store, UPC::BIGINT AS upc, WEEK::SMALLINT AS week, MOVE::INT AS units, QTY::SMALLINT AS qty,
           PRICE::FLOAT AS price, nullif(trim(SALE), '') AS code, PROFIT::FLOAT AS profit, OK::TINYINT AS ok
    FROM read_csv('{csv}', header = true)
) TO '{parquet}' (FORMAT parquet, COMPRESSION zstd);
