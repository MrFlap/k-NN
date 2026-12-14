/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.memoryoptsearch.faiss;

import lombok.SneakyThrows;
import org.opensearch.knn.index.VectorDataType;
import org.opensearch.knn.common.KNNConstants;
import org.apache.lucene.codecs.hnsw.FlatVectorsReader;
import org.apache.lucene.index.FieldInfo;
import org.apache.lucene.index.FloatVectorValues;
import org.apache.lucene.index.VectorEncoding;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.IOContext;
import org.apache.lucene.store.IndexOutput;
import org.opensearch.knn.KNNTestCase;
import org.opensearch.knn.index.codec.KNNCodecTestUtil;
import org.opensearch.knn.memoryoptsearch.FaissIndexTestUtils;
import org.opensearch.knn.memoryoptsearch.faiss.binary.FaissBinaryHnswIndex;
import org.opensearch.knn.memoryoptsearch.faiss.binary.FaissBinaryIndex;
import org.opensearch.knn.memoryoptsearch.faiss.cagra.FaissHNSWCagraIndex;

import java.io.IOException;
import java.lang.reflect.Field;
import java.nio.charset.StandardCharsets;

import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;
import static org.opensearch.knn.common.KNNConstants.SQ_CONFIG;

public class FaissFlatIndexFactoryTests extends KNNTestCase {

    @SneakyThrows
    public void testCreate_whenSQOneBitField_thenReturnsFaissScalarQuantizedFlatIndex() {
        FieldInfo fieldInfo = KNNCodecTestUtil.FieldInfoBuilder.builder("test_field").addAttribute(SQ_CONFIG, "bits=1").build();
        FlatVectorsReader mockReader = mock(FlatVectorsReader.class);

        FaissBinaryIndex result = FaissFlatIndexFactory.createBinaryIndex(fieldInfo, mockReader);

        assertNotNull(result);
        assertTrue(result instanceof FaissScalarQuantizedFlatIndex);
    }

    @SneakyThrows
    public void testCreate_whenSQTwoBitField_thenReturnsFaissScalarQuantizedFlatIndex() {
        FieldInfo fieldInfo = KNNCodecTestUtil.FieldInfoBuilder.builder("test_field").addAttribute(SQ_CONFIG, "bits=2").build();
        FlatVectorsReader mockReader = mock(FlatVectorsReader.class);

        FaissBinaryIndex result = FaissFlatIndexFactory.createBinaryIndex(fieldInfo, mockReader);

        assertNotNull(result);
        assertTrue(result instanceof FaissScalarQuantizedFlatIndex);
    }

    @SneakyThrows
    public void testCreate_whenSQFourBitField_thenReturnsFaissScalarQuantizedFlatIndex() {
        FieldInfo fieldInfo = KNNCodecTestUtil.FieldInfoBuilder.builder("test_field").addAttribute(SQ_CONFIG, "bits=4").build();
        FlatVectorsReader mockReader = mock(FlatVectorsReader.class);

        FaissBinaryIndex result = FaissFlatIndexFactory.createBinaryIndex(fieldInfo, mockReader);

        assertNotNull(result);
        assertTrue(result instanceof FaissScalarQuantizedFlatIndex);
    }

    @SneakyThrows
    public void testCreate_whenSQFP16Field_thenReturnsNull() {
        // bits=16 is fp16 (not an MOS width); the flat proxy should not be wired.
        FieldInfo fieldInfo = KNNCodecTestUtil.FieldInfoBuilder.builder("test_field").addAttribute(SQ_CONFIG, "bits=16").build();
        FlatVectorsReader mockReader = mock(FlatVectorsReader.class);

        FaissBinaryIndex result = FaissFlatIndexFactory.createBinaryIndex(fieldInfo, mockReader);

        assertNull(result);
    }

    @SneakyThrows
    public void testCreate_whenNonSQField_thenReturnsNull() {
        FieldInfo fieldInfo = KNNCodecTestUtil.FieldInfoBuilder.builder("test_field").build();
        FlatVectorsReader mockReader = mock(FlatVectorsReader.class);

        FaissBinaryIndex result = FaissFlatIndexFactory.createBinaryIndex(fieldInfo, mockReader);

        assertNull(result);
    }

    @SneakyThrows
    public void testMaybeSetFlatIndex_whenEmptyFlatVectors_thenSetsFlatBinaryIndex() {
        FlatVectorsReader mockReader = mock(FlatVectorsReader.class);

        final FaissHNSW faissHNSW = mock(FaissHNSW.class);
        FaissBinaryHnswIndex hnswIndex = new FaissBinaryHnswIndex(FaissBinaryHnswIndex.IBHF, faissHNSW);
        hnswIndex.setStorage(null);

        FaissIdMapIndex idMapIndex = mock(FaissIdMapIndex.class);
        when(idMapIndex.getNestedIndex()).thenReturn(hnswIndex);

        FieldInfo fieldInfo = mock(FieldInfo.class);
        when(fieldInfo.getName()).thenReturn("test_field");
        when(fieldInfo.getAttribute(SQ_CONFIG)).thenReturn("bits=1");

        FaissFlatIndexFactory.maybeSetFlatBinaryIndex(idMapIndex, fieldInfo, mockReader);

        assertNotNull(hnswIndex.getStorage());
        assertTrue(hnswIndex.getStorage() instanceof FaissScalarQuantizedFlatIndex);
    }

    @SneakyThrows
    public void testMaybeSetFlatIndex_whenFlatVectorsNotEmptyBinaryIndex_thenDoesNotOverwrite() {
        FlatVectorsReader mockReader = mock(FlatVectorsReader.class);

        final FaissHNSW faissHNSW = mock(FaissHNSW.class);
        FaissBinaryHnswIndex hnswIndex = new FaissBinaryHnswIndex(FaissBinaryHnswIndex.IBHF, faissHNSW);
        final FaissBinaryHnswIndex existing = mock(FaissBinaryHnswIndex.class);
        hnswIndex.setStorage(existing);

        FaissIdMapIndex idMapIndex = mock(FaissIdMapIndex.class);
        when(idMapIndex.getNestedIndex()).thenReturn(hnswIndex);

        FieldInfo fieldInfo = mock(FieldInfo.class);
        when(fieldInfo.getName()).thenReturn("test_field");

        FaissFlatIndexFactory.maybeSetFlatBinaryIndex(idMapIndex, fieldInfo, mockReader);

        assertSame(existing, hnswIndex.getStorage());
    }

    @SneakyThrows
    public void testMaybeSetFlatIndex_whenNotIdMapBinaryIndex_thenNoOp() {
        FaissIndex nonIdMapIndex = mock(FaissIndex.class);
        FieldInfo fieldInfo = mock(FieldInfo.class);
        when(fieldInfo.getName()).thenReturn("test_field");

        // Should complete without throwing
        FaissFlatIndexFactory.maybeSetFlatBinaryIndex(nonIdMapIndex, fieldInfo, mock(FlatVectorsReader.class));
    }

    @SneakyThrows
    public void testMaybeSetFlatBinaryIndex_whenNestedIsNotHNSW_thenNoOp() {
        FaissIdMapIndex idMapIndex = mock(FaissIdMapIndex.class);
        when(idMapIndex.getNestedIndex()).thenReturn(mock(FaissIndex.class));

        FieldInfo fieldInfo = mock(FieldInfo.class);
        when(fieldInfo.getName()).thenReturn("test_field");

        // Should complete without throwing
        FaissFlatIndexFactory.maybeSetFlatBinaryIndex(idMapIndex, fieldInfo, mock(FlatVectorsReader.class));
    }

    @SneakyThrows
    public void testMaybeSetFlatBinaryIndex_whenUnsupportedMetricType_thenThrowsIllegalArgument() {
        final FaissHNSW faissHNSW = mock(FaissHNSW.class);
        FaissBinaryHnswIndex hnswIndex = new FaissBinaryHnswIndex(FaissBinaryHnswIndex.IBHF, faissHNSW);
        hnswIndex.setStorage(null);

        FaissIdMapIndex idMapIndex = new FaissIdMapIndex(FaissIdMapIndex.IXMP);
        Field nestedIndexField = FaissIdMapIndex.class.getDeclaredField("nestedIndex");
        nestedIndexField.setAccessible(true);
        nestedIndexField.set(idMapIndex, hnswIndex);

        // Set metricType to an out-of-bounds value via reflection on FaissBinaryIndex
        Field metricTypeField = FaissBinaryIndex.class.getDeclaredField("metricType");
        metricTypeField.setAccessible(true);
        metricTypeField.setInt(idMapIndex, 99);

        FieldInfo fieldInfo = KNNCodecTestUtil.FieldInfoBuilder.builder("test_field").addAttribute(SQ_CONFIG, "bits=1").build();

        IllegalArgumentException e = expectThrows(
            IllegalArgumentException.class,
            () -> FaissFlatIndexFactory.maybeSetFlatBinaryIndex(idMapIndex, fieldInfo, mock(FlatVectorsReader.class))
        );
        assertTrue(e.getMessage().contains("Unsupported metric type"));
    }

    @SneakyThrows
    public void testMaybeSetFlatIndex_whenFlatBinaryIndexFactoryReturnsNull_thenThrowsIllegalState() {
        final FaissHNSW faissHNSW = mock(FaissHNSW.class);
        FaissBinaryHnswIndex hnswIndex = new FaissBinaryHnswIndex(FaissBinaryHnswIndex.IBHF, faissHNSW);
        hnswIndex.setStorage(null);

        FaissIdMapIndex idMapIndex = new FaissIdMapIndex(FaissIdMapIndex.IXMP);
        Field nestedIndexField = FaissIdMapIndex.class.getDeclaredField("nestedIndex");
        nestedIndexField.setAccessible(true);
        nestedIndexField.set(idMapIndex, hnswIndex);

        FieldInfo nonSQFieldInfo = KNNCodecTestUtil.FieldInfoBuilder.builder("test_field").build();

        try {
            FaissFlatIndexFactory.maybeSetFlatBinaryIndex(idMapIndex, nonSQFieldInfo, mock(FlatVectorsReader.class));
            fail("Expected IllegalStateException");
        } catch (IllegalStateException e) {
            assertTrue(e.getMessage().contains(FaissEmptyIndex.class.getName()));
        }
    }

    @SneakyThrows
    public void testMaybeSetFlatIndex_whenCagraWithEmptyFlatVectors_thenSetsFlatIndex() {
        FlatVectorsReader mockReader = mock(FlatVectorsReader.class);

        FaissHNSWCagraIndex cagraIndex = new FaissHNSWCagraIndex(FaissHNSWCagraIndex.IHNC);
        cagraIndex.setFlatVectors(FaissEmptyIndex.INSTANCE);

        FaissIdMapIndex idMapIndex = mock(FaissIdMapIndex.class);
        when(idMapIndex.getNestedIndex()).thenReturn(cagraIndex);

        FieldInfo fieldInfo = mock(FieldInfo.class);
        when(fieldInfo.getName()).thenReturn("test_field");
        when(fieldInfo.getAttribute(SQ_CONFIG)).thenReturn("bits=1");

        FaissFlatIndexFactory.maybeSetFlatBinaryIndex(idMapIndex, fieldInfo, mockReader);

        assertNotNull(cagraIndex.getFlatVectors());
        assertFalse(FaissEmptyIndex.isEmptyIndex(cagraIndex.getFlatVectors()));
        assertTrue(cagraIndex.getFlatVectors() instanceof FaissScalarQuantizedFlatIndex);
    }

    @SneakyThrows
    public void testMaybeSetFlatIndex_whenCagraWithExistingFlatVectors_thenNoOp() {
        FlatVectorsReader mockReader = mock(FlatVectorsReader.class);

        FaissHNSWCagraIndex cagraIndex = new FaissHNSWCagraIndex(FaissHNSWCagraIndex.IHNC);
        FaissIndex existingFlat = mock(FaissIndex.class);
        cagraIndex.setFlatVectors(existingFlat);

        FaissIdMapIndex idMapIndex = mock(FaissIdMapIndex.class);
        when(idMapIndex.getNestedIndex()).thenReturn(cagraIndex);

        FieldInfo fieldInfo = mock(FieldInfo.class);
        when(fieldInfo.getName()).thenReturn("test_field");

        FaissFlatIndexFactory.maybeSetFlatBinaryIndex(idMapIndex, fieldInfo, mockReader);

        assertSame(existingFlat, cagraIndex.getFlatVectors());
    }

    @SneakyThrows
    public void testMaybeSetFlatIndex_whenCagraWithEmptyFlatVectorsAndNonSQField_thenThrows() {
        FlatVectorsReader mockReader = mock(FlatVectorsReader.class);

        FaissHNSWCagraIndex cagraIndex = new FaissHNSWCagraIndex(FaissHNSWCagraIndex.IHNC);
        cagraIndex.setFlatVectors(FaissEmptyIndex.INSTANCE);

        FaissIdMapIndex idMapIndex = mock(FaissIdMapIndex.class);
        when(idMapIndex.getNestedIndex()).thenReturn(cagraIndex);

        // Byte vectors have no Lucene-backed flat storage to wire in
        FieldInfo fieldInfo = KNNCodecTestUtil.FieldInfoBuilder.builder("test_field")
            .addAttribute(KNNConstants.VECTOR_DATA_TYPE_FIELD, VectorDataType.BYTE.getValue())
            .build();

        try {
            FaissFlatIndexFactory.maybeSetFlatBinaryIndex(idMapIndex, fieldInfo, mockReader);
            fail("Expected IllegalStateException");
        } catch (IllegalStateException e) {
            assertTrue(e.getMessage().contains("CAGRA"));
        }
    }

    @SneakyThrows
    public void testMaybeSetFlatIndex_whenCagraWithEmptyFlatVectorsAndFloatField_thenSetsLuceneFloatFlatIndex() {
        FaissHNSWCagraIndex cagraIndex = new FaissHNSWCagraIndex(FaissHNSWCagraIndex.IHNC);
        cagraIndex.setFlatVectors(FaissEmptyIndex.INSTANCE);

        FaissIdMapIndex idMapIndex = mock(FaissIdMapIndex.class);
        when(idMapIndex.getNestedIndex()).thenReturn(cagraIndex);

        FieldInfo fieldInfo = KNNCodecTestUtil.FieldInfoBuilder.builder("test_field")
            .addAttribute(KNNConstants.VECTOR_DATA_TYPE_FIELD, VectorDataType.FLOAT.getValue())
            .build();

        FaissFlatIndexFactory.maybeSetFlatBinaryIndex(idMapIndex, fieldInfo, mock(FlatVectorsReader.class));

        assertTrue(cagraIndex.getFlatVectors() instanceof FaissLuceneFloatFlatIndex);
        assertEquals(VectorEncoding.FLOAT32, cagraIndex.getVectorEncoding());
    }

    @SneakyThrows
    public void testCreate_whenHalfFloatField_thenReturnsNull() {
        FieldInfo fieldInfo = KNNCodecTestUtil.FieldInfoBuilder.builder("test_field")
            .addAttribute(KNNConstants.VECTOR_DATA_TYPE_FIELD, VectorDataType.HALF_FLOAT.getValue())
            .build();
        FlatVectorsReader mockReader = mock(FlatVectorsReader.class);

        assertNull(FaissFlatIndexFactory.createFlatIndex(fieldInfo, mockReader));
    }

    @SneakyThrows
    public void testCreate_whenFloatField_thenReturnsLuceneFloatFlatIndex() {
        // A graph-only fp32 file (remote build with skip_stored_vectors) reads its vectors from Lucene's .vec.
        FieldInfo fieldInfo = KNNCodecTestUtil.FieldInfoBuilder.builder("test_field")
            .addAttribute(KNNConstants.VECTOR_DATA_TYPE_FIELD, VectorDataType.FLOAT.getValue())
            .build();
        FlatVectorsReader mockReader = mock(FlatVectorsReader.class);
        FloatVectorValues luceneVectors = mock(FloatVectorValues.class);
        when(mockReader.getFloatVectorValues("test_field")).thenReturn(luceneVectors);

        FaissIndex result = FaissFlatIndexFactory.createFlatIndex(fieldInfo, mockReader);

        assertTrue(result instanceof FaissLuceneFloatFlatIndex);
        assertEquals(VectorEncoding.FLOAT32, result.getVectorEncoding());
        assertSame(luceneVectors, result.getFloatValues(null));
        // Never handed to the binary HNSW graph, which needs a FaissBinaryIndex.
        assertNull(FaissFlatIndexFactory.createBinaryIndex(fieldInfo, mockReader));
    }

    @SneakyThrows
    public void testCreate_whenFloatFieldWithQuantizationConfig_thenReturnsNull() {
        FieldInfo fieldInfo = KNNCodecTestUtil.FieldInfoBuilder.builder("test_field")
            .addAttribute(KNNConstants.VECTOR_DATA_TYPE_FIELD, VectorDataType.FLOAT.getValue())
            .addAttribute(KNNConstants.QFRAMEWORK_CONFIG, "type=binary,bits=1")
            .build();

        assertNull(FaissFlatIndexFactory.createFlatIndex(fieldInfo, mock(FlatVectorsReader.class)));
    }

    @SneakyThrows
    public void testIsGraphOnly() {
        final byte[] fullFile = FaissIndexTestUtils.readResourceBytes(
            "data/memoryoptsearch/faiss_cagra_flat_float_300_vectors_768_dims.bin"
        );
        try (Directory directory = newFSDirectory(createTempDir())) {
            writeFile(directory, "full.faiss", fullFile);
            writeFile(directory, "graph.faiss", FaissIndexTestUtils.withoutFloatStorage(fullFile, 300, 768));
            writeFile(directory, "unparsed.faiss", "IwFl".getBytes(StandardCharsets.US_ASCII));

            assertFalse(FaissFlatIndexFactory.isGraphOnly(directory, "full.faiss"));
            assertTrue(FaissFlatIndexFactory.isGraphOnly(directory, "graph.faiss"));
            // Index types the memory-optimized loader does not parse are left to the native engine
            assertFalse(FaissFlatIndexFactory.isGraphOnly(directory, "unparsed.faiss"));
        }
    }

    private static void writeFile(final Directory directory, final String fileName, final byte[] bytes) throws IOException {
        try (IndexOutput output = directory.createOutput(fileName, IOContext.DEFAULT)) {
            output.writeBytes(bytes, bytes.length);
        }
    }

    @SneakyThrows
    public void testCreate_whenSQOneBitAndHalfFloat_thenSQOneBitWins() {
        // The sq,1-bit branch is checked first: a half_float sq,1-bit field must still reconstruct via
        // FaissScalarQuantizedFlatIndex, not the half-float flat index.
        FieldInfo fieldInfo = KNNCodecTestUtil.FieldInfoBuilder.builder("test_field")
            .addAttribute(SQ_CONFIG, "bits=1")
            .addAttribute(KNNConstants.VECTOR_DATA_TYPE_FIELD, VectorDataType.HALF_FLOAT.getValue())
            .build();
        FlatVectorsReader mockReader = mock(FlatVectorsReader.class);

        FaissIndex result = FaissFlatIndexFactory.createFlatIndex(fieldInfo, mockReader);

        assertTrue(result instanceof FaissScalarQuantizedFlatIndex);
    }

    @SneakyThrows
    public void testCreate_whenByteField_thenReturnsNull() {
        FieldInfo fieldInfo = KNNCodecTestUtil.FieldInfoBuilder.builder("test_field")
            .addAttribute(KNNConstants.VECTOR_DATA_TYPE_FIELD, VectorDataType.BYTE.getValue())
            .build();
        assertNull(FaissFlatIndexFactory.createFlatIndex(fieldInfo, mock(FlatVectorsReader.class)));
    }

    @SneakyThrows
    public void testCreate_whenSqSixteenBitFloatField_thenReturnsNull() {
        // Regression guard: FLOAT + sq,16 is the fp16-for-faiss dedup case, deliberately out of scope.
        // It must not be mistaken for half-float flat storage.
        FieldInfo fieldInfo = KNNCodecTestUtil.FieldInfoBuilder.builder("test_field")
            .addAttribute(KNNConstants.VECTOR_DATA_TYPE_FIELD, VectorDataType.FLOAT.getValue())
            .addAttribute(SQ_CONFIG, "bits=16")
            .build();
        assertNull(FaissFlatIndexFactory.createFlatIndex(fieldInfo, mock(FlatVectorsReader.class)));
    }
}
