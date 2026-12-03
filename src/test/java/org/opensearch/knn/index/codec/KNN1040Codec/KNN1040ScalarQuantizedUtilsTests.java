/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.codec.KNN1040Codec;

import lombok.SneakyThrows;
import lombok.extern.log4j.Log4j2;
import org.apache.lucene.codecs.hnsw.FlatVectorsReader;
import org.apache.lucene.index.SegmentReadState;
import org.apache.lucene.index.VectorSimilarityFunction;
import org.apache.lucene.store.MMapDirectory;
import org.apache.lucene.util.quantization.OptimizedScalarQuantizer;
import org.apache.lucene.util.quantization.QuantizedByteVectorValues;
import org.apache.lucene.util.quantization.QuantizedByteVectorValues.ScalarEncoding;
import org.apache.lucene.index.KnnVectorValues;
import org.apache.lucene.index.VectorEncoding;
import org.opensearch.knn.KNNTestCase;

import java.io.IOException;
import java.util.Random;

import static org.opensearch.knn.index.codec.KNN1040Codec.KNN1040ScalarQuantizedTestUtils.FIELD_NAME;
import static org.opensearch.knn.index.codec.KNN1040Codec.KNN1040ScalarQuantizedTestUtils.NUM_VECTORS;
import static org.opensearch.knn.index.codec.KNN1040Codec.KNN1040ScalarQuantizedTestUtils.writeQuantizedVectors;

import static org.mockito.Mockito.mock;

@Log4j2
public class KNN1040ScalarQuantizedUtilsTests extends KNNTestCase {

    /**
     * A concrete stub extending KnnVectorValues that declares the private field
     * {@code quantizedVectorValues} so that reflection-based extraction succeeds.
     */
    static class StubVectorValues extends KnnVectorValues {
        private QuantizedByteVectorValues quantizedVectorValues;

        @Override
        public int dimension() {
            return 0;
        }

        @Override
        public int size() {
            return 0;
        }

        @Override
        public KnnVectorValues copy() throws IOException {
            return this;
        }

        @Override
        public VectorEncoding getEncoding() {
            return VectorEncoding.FLOAT32;
        }
    }

    @SneakyThrows
    public void testExtractQuantizedByteVectorValues_whenFieldExists_thenReturnsValue() {
        // Arrange: create stub and set the private field via reflection
        StubVectorValues stub = new StubVectorValues();
        QuantizedByteVectorValues expected = mock(QuantizedByteVectorValues.class);

        java.lang.reflect.Field field = StubVectorValues.class.getDeclaredField("quantizedVectorValues");
        field.setAccessible(true);
        field.set(stub, expected);

        // Act
        QuantizedByteVectorValues result = KNN1040ScalarQuantizedUtils.extractQuantizedByteVectorValues(stub);

        // Assert: the returned reference is the exact same object
        assertSame(expected, result);
    }

    public void testExtractQuantizedByteVectorValues_whenFieldMissing_thenThrowsIOException() {
        // Arrange: a Mockito mock of KnnVectorValues lacks the quantizedVectorValues field
        KnnVectorValues mockValues = mock(KnnVectorValues.class);

        // Act & Assert
        IOException exception = expectThrows(
            IOException.class,
            () -> KNN1040ScalarQuantizedUtils.extractQuantizedByteVectorValues(mockValues)
        );

        assertTrue(exception.getMessage().contains("incompatible Lucene version"));
        assertTrue(exception.getCause() instanceof NoSuchFieldException);
    }

    @SneakyThrows
    public void testSingleBitQuantizedValues_whenOneBitField_thenReturnsStoredCodes() {
        try (MMapDirectory dir = new MMapDirectory(createTempDir())) {
            final KNN1040ScalarQuantizedVectorsFormat format = new KNN1040ScalarQuantizedVectorsFormat(
                ScalarEncoding.SINGLE_BIT_QUERY_NIBBLE
            );
            final SegmentReadState state = writeQuantizedVectors(dir, "_0", format, 1, new Random(42));
            try (FlatVectorsReader reader = format.fieldsReader(state)) {
                // The public reader API must return the same codes the reflective read does.
                assertQuantizedValuesEqual(
                    KNN1040ScalarQuantizedUtils.extractQuantizedByteVectorValues(reader.getFloatVectorValues(FIELD_NAME)),
                    KNN1040ScalarQuantizedUtils.singleBitQuantizedValues(reader, state.fieldInfos.fieldInfo(FIELD_NAME))
                );
            }
        }
    }

    public void testSingleBitQuantizedValues_whenMultiBitField_thenMatchesLuceneOneBitCodes() {
        for (VectorSimilarityFunction similarity : new VectorSimilarityFunction[] {
            VectorSimilarityFunction.EUCLIDEAN,
            VectorSimilarityFunction.COSINE }) {
            assertMultiBitFieldMatchesOneBitCodes(ScalarEncoding.DIBIT_QUERY_NIBBLE, 2, similarity);
            assertMultiBitFieldMatchesOneBitCodes(ScalarEncoding.PACKED_NIBBLE, 4, similarity);
        }
    }

    /**
     * Writes the same vectors as a 1-bit and an N-bit field; the 1-bit view of the N-bit field must match Lucene's own
     * 1-bit codes and corrections, since both fields share the same centroid.
     */
    @SneakyThrows
    private void assertMultiBitFieldMatchesOneBitCodes(ScalarEncoding encoding, int bits, VectorSimilarityFunction similarity) {
        try (MMapDirectory dir = new MMapDirectory(createTempDir())) {
            final KNN1040ScalarQuantizedVectorsFormat oneBitFormat = new KNN1040ScalarQuantizedVectorsFormat(
                ScalarEncoding.SINGLE_BIT_QUERY_NIBBLE
            );
            final KNN1040ScalarQuantizedVectorsFormat multiBitFormat = new KNN1040ScalarQuantizedVectorsFormat(encoding);
            final SegmentReadState oneBitState = writeQuantizedVectors(dir, "_0", oneBitFormat, 1, similarity, new Random(42));
            final SegmentReadState multiBitState = writeQuantizedVectors(dir, "_1", multiBitFormat, bits, similarity, new Random(42));

            try (
                FlatVectorsReader oneBitReader = oneBitFormat.fieldsReader(oneBitState);
                FlatVectorsReader multiBitReader = multiBitFormat.fieldsReader(multiBitState)
            ) {
                final QuantizedByteVectorValues expected = KNN1040ScalarQuantizedUtils.extractQuantizedByteVectorValues(
                    oneBitReader.getFloatVectorValues(FIELD_NAME)
                );
                final QuantizedByteVectorValues actual = KNN1040ScalarQuantizedUtils.singleBitQuantizedValues(
                    multiBitReader,
                    multiBitState.fieldInfos.fieldInfo(FIELD_NAME)
                );
                assertQuantizedValuesEqual(expected, actual);
            }
        }
    }

    private static void assertQuantizedValuesEqual(QuantizedByteVectorValues expected, QuantizedByteVectorValues actual)
        throws IOException {
        assertEquals(ScalarEncoding.SINGLE_BIT_QUERY_NIBBLE, actual.getScalarEncoding());
        assertEquals(NUM_VECTORS, actual.size());
        assertEquals(expected.getCentroidDP(), actual.getCentroidDP(), 0f);
        for (int ord = 0; ord < NUM_VECTORS; ord++) {
            assertArrayEquals(expected.vectorValue(ord), actual.vectorValue(ord));
            final OptimizedScalarQuantizer.QuantizationResult want = expected.getCorrectiveTerms(ord);
            final OptimizedScalarQuantizer.QuantizationResult got = actual.getCorrectiveTerms(ord);
            assertEquals(want.lowerInterval(), got.lowerInterval(), 0f);
            assertEquals(want.upperInterval(), got.upperInterval(), 0f);
            assertEquals(want.additionalCorrection(), got.additionalCorrection(), 0f);
            assertEquals(want.quantizedComponentSum(), got.quantizedComponentSum());
        }
    }
}
