/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.memoryoptsearch.faiss;

import java.util.Locale;

import org.apache.lucene.codecs.hnsw.FlatVectorsReader;
import org.apache.lucene.index.ByteVectorValues;
import org.apache.lucene.index.FloatVectorValues;
import org.apache.lucene.index.VectorEncoding;
import org.apache.lucene.store.IndexInput;

import java.io.IOException;

/**
 * A virtual FaissIndex that serves as the flat float storage of a FAISS HNSW graph written without it
 * (remote build with skip_stored_vectors, IO_FLAG_SKIP_STORAGE). The full-precision float vectors are read from
 * Lucene's flat vectors reader (.vec), which holds the same vectors in the same order as the graph.
 * Dimension, vector count and metric still come from the FAISS headers of the enclosing indices.
 */
public class FaissLuceneFloatFlatIndex extends FaissIndex {
    static final String FAISS_LUCENE_FLOAT_FLAT_INDEX = "FaissLuceneFloatFlatIndex";

    private final FlatVectorsReader flatVectorsReader;
    private final String fieldName;

    public FaissLuceneFloatFlatIndex(final FlatVectorsReader flatVectorsReader, final String fieldName) {
        super(FAISS_LUCENE_FLOAT_FLAT_INDEX);
        this.flatVectorsReader = flatVectorsReader;
        this.fieldName = fieldName;
    }

    @Override
    protected void doLoad(IndexInput input) {
        // No-op: the vectors are in Lucene's flat vectors file, not the faiss file.
    }

    @Override
    public VectorEncoding getVectorEncoding() {
        return VectorEncoding.FLOAT32;
    }

    @Override
    public FloatVectorValues getFloatValues(IndexInput indexInput) throws IOException {
        return flatVectorsReader.getFloatVectorValues(fieldName);
    }

    @Override
    public ByteVectorValues getByteValues(IndexInput indexInput) {
        throw new UnsupportedOperationException(
            String.format(Locale.ROOT, "%s does not support byte vector values.", FAISS_LUCENE_FLOAT_FLAT_INDEX)
        );
    }
}
