/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.memoryoptsearch;

import java.nio.charset.StandardCharsets;

import lombok.SneakyThrows;
import org.apache.lucene.codecs.hnsw.FlatVectorScorerUtil;
import org.apache.lucene.codecs.hnsw.FlatVectorsReader;
import org.apache.lucene.codecs.hnsw.FlatVectorsScorer;
import org.apache.lucene.codecs.lucene104.Lucene104ScalarQuantizedVectorScorer;
import org.apache.lucene.index.FieldInfo;
import org.apache.lucene.index.FloatVectorValues;
import org.apache.lucene.index.KnnVectorValues;
import org.apache.lucene.search.AcceptDocs;
import org.apache.lucene.search.DocIdSetIterator;
import org.apache.lucene.search.ScoreDoc;
import org.apache.lucene.search.TopKnnCollector;
import org.apache.lucene.search.VectorScorer;
import org.apache.lucene.search.knn.KnnSearchStrategy;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.IOContext;
import org.apache.lucene.store.IndexInput;
import org.apache.lucene.store.IndexOutput;
import org.mockito.MockedStatic;
import org.opensearch.knn.KNNTestCase;
import org.opensearch.knn.common.KNNConstants;
import org.opensearch.knn.index.SpaceType;
import org.opensearch.knn.index.VectorDataType;
import org.opensearch.knn.index.codec.KNNCodecTestUtil;
import org.opensearch.knn.index.codec.scorer.NativeEngines990KnnVectorsScorer;
import org.opensearch.knn.memoryoptsearch.faiss.FaissFlatIndexFactory;
import org.opensearch.knn.memoryoptsearch.faiss.FaissHNSW;
import org.opensearch.knn.memoryoptsearch.faiss.FaissIdMapIndex;
import org.opensearch.knn.memoryoptsearch.faiss.FaissIndex;
import org.opensearch.knn.memoryoptsearch.faiss.FaissMemoryOptimizedSearcherFactory;
import org.opensearch.knn.memoryoptsearch.faiss.FaissScalarQuantizedFlatIndex;
import org.opensearch.knn.memoryoptsearch.faiss.UnsupportedFaissIndexException;
import org.opensearch.knn.memoryoptsearch.faiss.binary.FaissBinaryHnswIndex;

import java.io.IOException;
import java.lang.reflect.Field;
import java.nio.file.Path;
import java.util.Collections;
import java.util.UUID;

import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.mockStatic;
import static org.mockito.Mockito.when;

public class FaissMemoryOptimizedSearcherFactoryTests extends KNNTestCase {

    private static final FlatVectorsScorer LUCENE99_SCORER = FlatVectorScorerUtil.getLucene99FlatVectorsScorer();
    private static final FlatVectorsScorer SQ_SCORER = new Lucene104ScalarQuantizedVectorScorer(LUCENE99_SCORER);
    private static final FlatVectorsScorer SCORER = LUCENE99_SCORER;
    // The scorer the fp32 flat vectors reader hands out
    private static final FlatVectorsScorer FLOAT_SCORER = new NativeEngines990KnnVectorsScorer(LUCENE99_SCORER);
    private static final int NUM_VECTORS = 300;
    private static final int DIMENSION = 768;

    @SneakyThrows
    public void testCreateVectorSearcher_whenScalarQuantizedFieldWith1Bit_thenWiresFlatIndexAndScorer() {
        final FaissMemoryOptimizedSearcherFactory factory = new FaissMemoryOptimizedSearcherFactory();
        final Path tempDir = createTempDir(UUID.randomUUID().toString());
        final String fileName = "_0_test_field.faiss";

        // Build a mock index tree: FaissIdMapIndex -> FaissHNSWIndex -> FaissEmptyIndex
        // so that maybeSetFlatIndex replaces the empty storage with FaissScalarQuantizedFlatIndex
        final FaissHNSW faissHNSW = mock(FaissHNSW.class);
        final FaissBinaryHnswIndex hnswIndex = new FaissBinaryHnswIndex(FaissBinaryHnswIndex.IBHF, faissHNSW);
        hnswIndex.setStorage(null);

        // Set nested index
        final FaissIdMapIndex idMapIndex = new FaissIdMapIndex(FaissIdMapIndex.IXMP);
        final Field nestedIndexField = FaissIdMapIndex.class.getDeclaredField("nestedIndex");
        nestedIndexField.setAccessible(true);
        nestedIndexField.set(idMapIndex, hnswIndex);

        // Set Hnsw index
        final Field hnswGetterField = FaissIdMapIndex.class.getDeclaredField("hnswGetter");
        hnswGetterField.setAccessible(true);
        hnswGetterField.set(idMapIndex, hnswIndex);

        // Set space type
        final Field spaceTypeField = FaissIndex.class.getDeclaredField("spaceType");
        spaceTypeField.setAccessible(true);
        spaceTypeField.set(idMapIndex, SpaceType.L2);

        // Setting field info
        final FieldInfo fieldInfo = mock(FieldInfo.class);
        when(fieldInfo.getAttribute(KNNConstants.SQ_CONFIG)).thenReturn("bits=1");
        when(fieldInfo.getAttribute(KNNConstants.SPACE_TYPE)).thenReturn(SpaceType.L2.getValue());
        when(fieldInfo.getName()).thenReturn("test_field");

        // Set flat vector scorer
        final FlatVectorsReader flatVectorsReader = mock(FlatVectorsReader.class);
        when(flatVectorsReader.getFlatVectorScorer(any())).thenReturn(SQ_SCORER);

        try (Directory directory = newFSDirectory(tempDir)) {
            try (IndexOutput output = directory.createOutput(fileName, IOContext.DEFAULT)) {
                output.writeBytes(new byte[16], 16); // placeholder bytes, load is mocked
            }

            try (MockedStatic<FaissIndex> mockStaticFaissIndex = mockStatic(FaissIndex.class)) {
                mockStaticFaissIndex.when(() -> FaissIndex.load(any(IndexInput.class))).thenReturn(idMapIndex);

                final VectorSearcher searcher = factory.createVectorSearcher(
                    directory,
                    fileName,
                    fieldInfo,
                    IOContext.DEFAULT,
                    flatVectorsReader
                );

                assertNotNull(searcher);
                // Verify flat storage was wired in
                assertTrue(hnswIndex.getStorage() instanceof FaissScalarQuantizedFlatIndex);
                searcher.close();
            }
        }
    }

    @SneakyThrows
    public void testCreateVectorSearcher_whenValidFaissIndex_thenReturnsSearcher() {
        final FaissMemoryOptimizedSearcherFactory factory = new FaissMemoryOptimizedSearcherFactory();
        final Path tempDir = createTempDir(UUID.randomUUID().toString());
        final String fileName = "test_index.faiss";

        // Use a valid FAISS HNSW index binary (flat index types are not supported by the searcher)
        final byte[] indexBytes = loadResourceBytes("data/memoryoptsearch/faiss_cagra_flat_float_300_vectors_768_dims.bin");

        try (Directory directory = newFSDirectory(tempDir)) {
            try (IndexOutput output = directory.createOutput(fileName, IOContext.DEFAULT)) {
                output.writeBytes(indexBytes, indexBytes.length);
            }

            FieldInfo fieldInfo = mock(FieldInfo.class);
            when(fieldInfo.getAttribute(KNNConstants.SPACE_TYPE)).thenReturn(SpaceType.L2.getValue());

            FlatVectorsReader flatVectorsReader = mock(FlatVectorsReader.class);
            when(flatVectorsReader.getFlatVectorScorer(any())).thenReturn(SCORER);

            VectorSearcher searcher = factory.createVectorSearcher(directory, fileName, fieldInfo, IOContext.DEFAULT, flatVectorsReader);
            assertNotNull(searcher);
            searcher.close();
        }
    }

    @SneakyThrows
    public void testCreateVectorSearcher_whenUnsupportedIndex_thenThrowsAndClosesInput() {
        final FaissMemoryOptimizedSearcherFactory factory = new FaissMemoryOptimizedSearcherFactory();
        final Path tempDir = createTempDir(UUID.randomUUID().toString());
        final String fileName = "invalid_index.faiss";

        // Write garbage bytes that will fail FaissIndex.load with UnsupportedFaissIndexException
        try (Directory directory = newFSDirectory(tempDir)) {
            try (IndexOutput output = directory.createOutput(fileName, IOContext.DEFAULT)) {
                // Write an invalid FAISS index type header to trigger UnsupportedFaissIndexException
                // FAISS index format: first 4 bytes are a uint32 representing the index type string length,
                // followed by the index type string. We write a valid-looking but unsupported type.
                byte[] unsupportedType = "IxUNSUPPORTED".getBytes(StandardCharsets.UTF_8);
                output.writeInt(unsupportedType.length);
                output.writeBytes(unsupportedType, unsupportedType.length);
                // Pad with zeros to avoid EOF
                output.writeBytes(new byte[1024], 1024);
            }

            FieldInfo fieldInfo = mock(FieldInfo.class);
            when(fieldInfo.getAttribute(KNNConstants.SPACE_TYPE)).thenReturn(SpaceType.L2.getValue());

            FlatVectorsReader flatVectorsReader = mock(FlatVectorsReader.class);
            when(flatVectorsReader.getFlatVectorScorer(any())).thenReturn(SCORER);

            expectThrows(
                UnsupportedFaissIndexException.class,
                () -> factory.createVectorSearcher(directory, fileName, fieldInfo, IOContext.DEFAULT, flatVectorsReader)
            );
        }
    }

    @SneakyThrows
    public void testCreateVectorSearcher_whenIOExceptionOnOpen_thenThrowsIOException() {
        final FaissMemoryOptimizedSearcherFactory factory = new FaissMemoryOptimizedSearcherFactory();
        final Path tempDir = createTempDir(UUID.randomUUID().toString());

        try (Directory directory = newFSDirectory(tempDir)) {
            FieldInfo fieldInfo = mock(FieldInfo.class);
            FlatVectorsReader flatVectorsReader = mock(FlatVectorsReader.class);
            when(flatVectorsReader.getFlatVectorScorer(any())).thenReturn(SCORER);

            // File doesn't exist, should throw IOException
            expectThrows(
                IOException.class,
                () -> factory.createVectorSearcher(directory, "nonexistent.faiss", fieldInfo, IOContext.DEFAULT, flatVectorsReader)
            );
        }
    }

    @SneakyThrows
    public void testCreateVectorSearcher_whenUnsupportedIndex_thenIndexInputIsClosed() {
        final FaissMemoryOptimizedSearcherFactory factory = new FaissMemoryOptimizedSearcherFactory();
        final Path tempDir = createTempDir(UUID.randomUUID().toString());
        final String fileName = "invalid_index2.faiss";

        try (Directory directory = newFSDirectory(tempDir)) {
            try (IndexOutput output = directory.createOutput(fileName, IOContext.DEFAULT)) {
                byte[] unsupportedType = "IxUNSUPPORTED".getBytes(StandardCharsets.UTF_8);
                output.writeInt(unsupportedType.length);
                output.writeBytes(unsupportedType, unsupportedType.length);
                output.writeBytes(new byte[1024], 1024);
            }

            FieldInfo fieldInfo = mock(FieldInfo.class);
            when(fieldInfo.getAttribute(KNNConstants.SPACE_TYPE)).thenReturn(SpaceType.L2.getValue());

            FlatVectorsReader flatVectorsReader = mock(FlatVectorsReader.class);
            when(flatVectorsReader.getFlatVectorScorer(any())).thenReturn(SCORER);

            // Verify that after the exception, the IndexInput was properly closed
            // by confirming we can open the file again (no resource leak)
            try {
                factory.createVectorSearcher(directory, fileName, fieldInfo, IOContext.DEFAULT, flatVectorsReader);
                fail("Expected UnsupportedFaissIndexException");
            } catch (UnsupportedFaissIndexException e) {
                // Expected - now verify we can still open the file (no leaked handles)
                IndexInput input = directory.openInput(fileName, IOContext.DEFAULT);
                assertNotNull(input);
                input.close();
            }
        }
    }

    @SneakyThrows
    public void testCreateVectorSearcher_whenFloatGraphWithoutStorage_thenSearchesLuceneVectorsLikeFullFile() {
        // Base-level-only CAGRA starts from random entry points, so only exhaustive search is reproducible there.
        assertGraphOnlySearchesLikeFullFile("data/memoryoptsearch/faiss_cagra_flat_float_300_vectors_768_dims.bin", NUM_VECTORS);
        assertGraphOnlySearchesLikeFullFile(
            "data/memoryoptsearch/faiss_cagra2_multilayer_flat_float_300_vectors_768_dims.bin",
            10,
            NUM_VECTORS
        );
    }

    /**
     * Searches the remote-built fp32 index from its full file, and from the graph-only file skip_stored_vectors gets
     * back with the same vectors served by Lucene's flat vectors reader, and checks both give the same results.
     */
    @SneakyThrows
    private void assertGraphOnlySearchesLikeFullFile(final String resource, final int... ks) {
        final byte[] fullFile = FaissIndexTestUtils.readResourceBytes(resource);
        final FieldInfo fieldInfo = KNNCodecTestUtil.FieldInfoBuilder.builder("test_field")
            .addAttribute(KNNConstants.SPACE_TYPE, SpaceType.L2.getValue())
            .addAttribute(KNNConstants.VECTOR_DATA_TYPE_FIELD, VectorDataType.FLOAT.getValue())
            .build();
        final float[] query = new float[DIMENSION];
        for (int i = 0; i < DIMENSION; i++) {
            query[i] = randomFloat();
        }

        final FaissMemoryOptimizedSearcherFactory factory = new FaissMemoryOptimizedSearcherFactory();
        try (Directory directory = newFSDirectory(createTempDir())) {
            writeFile(directory, "full.faiss", fullFile);
            writeFile(directory, "graph.faiss", FaissIndexTestUtils.withoutFloatStorage(fullFile, NUM_VECTORS, DIMENSION));
            assertFalse(FaissFlatIndexFactory.isGraphOnly(directory, "full.faiss"));
            assertTrue(FaissFlatIndexFactory.isGraphOnly(directory, "graph.faiss"));

            try (IndexInput vectorsInput = directory.openInput("full.faiss", IOContext.DEFAULT)) {
                // Stands in for Lucene's .vec: the same vectors, in graph order, read off disk the same way
                final FaissIndex vectorsIndex = FaissIndex.load(vectorsInput);
                final FlatVectorsReader luceneFlatVectors = mock(FlatVectorsReader.class);
                when(luceneFlatVectors.getFloatVectorValues("test_field")).thenAnswer(
                    i -> vectorsIndex.getFloatValues(vectorsInput.clone())
                );
                when(luceneFlatVectors.getFlatVectorScorer(any())).thenReturn(FLOAT_SCORER);
                // The full file must not need Lucene's vectors: getFloatVectorValues answers null here
                final FlatVectorsReader scorerOnly = mock(FlatVectorsReader.class);
                when(scorerOnly.getFlatVectorScorer(any())).thenReturn(FLOAT_SCORER);

                try (
                    VectorSearcher full = factory.createVectorSearcher(directory, "full.faiss", fieldInfo, IOContext.DEFAULT, scorerOnly);
                    VectorSearcher graphOnly = factory.createVectorSearcher(
                        directory,
                        "graph.faiss",
                        fieldInfo,
                        IOContext.DEFAULT,
                        luceneFlatVectors
                    )
                ) {
                    graphOnly.warmUp();

                    // k below the vector count walks the graph, k at the vector count scores every vector
                    for (int k : ks) {
                        final ScoreDoc[] expected = search(full, query, k);
                        final ScoreDoc[] actual = search(graphOnly, query, k);
                        assertEquals(k, actual.length);
                        for (int i = 0; i < expected.length; i++) {
                            assertEquals(expected[i].doc, actual[i].doc);
                            assertEquals(expected[i].score, actual[i].score, 0f);
                        }
                    }

                    // Exact search scores the same vectors with the same scorer; one doc per vector, as from the flat vectors
                    final VectorScorer expected = full.getFloatVectorValues(denseIterator()).scorer(query);
                    final VectorScorer actual = graphOnly.getFloatVectorValues(denseIterator()).scorer(query);
                    int scored = 0;
                    for (int doc = actual.iterator().nextDoc(); doc != DocIdSetIterator.NO_MORE_DOCS; doc = actual.iterator().nextDoc()) {
                        assertEquals(doc, expected.iterator().nextDoc());
                        assertEquals(expected.score(), actual.score(), 0f);
                        ++scored;
                    }
                    assertEquals(NUM_VECTORS, scored);
                }
            }
        }
    }

    private static KnnVectorValues.DocIndexIterator denseIterator() {
        return FloatVectorValues.fromFloats(Collections.nCopies(NUM_VECTORS, new float[DIMENSION]), DIMENSION).iterator();
    }

    private static ScoreDoc[] search(final VectorSearcher searcher, final float[] query, final int k) throws IOException {
        final TopKnnCollector collector = new TopKnnCollector(k, Integer.MAX_VALUE, KnnSearchStrategy.Hnsw.DEFAULT);
        searcher.search(query, collector, AcceptDocs.fromLiveDocs(null, NUM_VECTORS));
        return collector.topDocs().scoreDocs;
    }

    private static void writeFile(final Directory directory, final String fileName, final byte[] bytes) throws IOException {
        try (IndexOutput output = directory.createOutput(fileName, IOContext.DEFAULT)) {
            output.writeBytes(bytes, bytes.length);
        }
    }

    @SneakyThrows
    private byte[] loadResourceBytes(String resourcePath) {
        return FaissHNSWTests.class.getClassLoader().getResourceAsStream(resourcePath).readAllBytes();
    }
}
