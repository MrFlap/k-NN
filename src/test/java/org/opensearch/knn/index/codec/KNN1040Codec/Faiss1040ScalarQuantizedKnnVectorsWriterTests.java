/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.codec.KNN1040Codec;

import lombok.SneakyThrows;
import org.apache.lucene.codecs.KnnFieldVectorsWriter;
import org.apache.lucene.codecs.KnnVectorsReader;
import org.apache.lucene.codecs.KnnVectorsWriter;
import org.apache.lucene.codecs.hnsw.FlatFieldVectorsWriter;
import org.apache.lucene.codecs.hnsw.FlatVectorsReader;
import org.apache.lucene.codecs.hnsw.FlatVectorsWriter;
import org.apache.lucene.index.DocValuesSkipIndexType;
import org.apache.lucene.index.DocValuesType;
import org.apache.lucene.index.FieldInfo;
import org.apache.lucene.index.FieldInfos;
import org.apache.lucene.index.FloatVectorValues;
import org.apache.lucene.index.IndexOptions;
import org.apache.lucene.index.KnnVectorValues;
import org.apache.lucene.index.MergeState;
import org.apache.lucene.index.SegmentInfo;
import org.apache.lucene.index.SegmentReadState;
import org.apache.lucene.index.SegmentWriteState;
import org.apache.lucene.index.Sorter;
import org.apache.lucene.index.VectorEncoding;
import org.apache.lucene.index.VectorSimilarityFunction;
import org.apache.lucene.codecs.lucene104.Lucene104ScalarQuantizedVectorsFormat;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.IOContext;
import org.apache.lucene.util.IOFunction;
import org.apache.lucene.util.InfoStream;
import org.apache.lucene.util.StringHelper;
import org.apache.lucene.util.Version;
import org.apache.lucene.util.hnsw.RandomVectorScorer;
import org.mockito.Mock;
import org.mockito.Mockito;
import org.mockito.MockitoAnnotations;
import org.opensearch.knn.KNNTestCase;
import org.opensearch.knn.common.KNNConstants;
import org.opensearch.knn.index.codec.nativeindex.NativeIndexBuildStrategy;
import org.opensearch.knn.index.codec.nativeindex.NativeIndexBuildStrategyFactory;
import org.opensearch.common.settings.ClusterSettings;
import org.opensearch.common.settings.Settings;
import org.opensearch.knn.common.featureflags.KNNFeatureFlags;
import org.opensearch.knn.index.VectorDataType;
import org.opensearch.knn.index.mapper.KNNVectorFieldMapper;
import org.opensearch.knn.memoryoptsearch.faiss.FaissIdMapIndex;
import org.opensearch.knn.memoryoptsearch.faiss.FaissIndex;
import org.opensearch.knn.memoryoptsearch.faiss.binary.FaissBinaryHnswIndex;
import org.apache.lucene.search.AcceptDocs;
import org.apache.lucene.search.ScoreDoc;
import org.apache.lucene.search.TopKnnCollector;
import org.apache.lucene.search.knn.KnnSearchStrategy;
import org.apache.lucene.store.IndexInput;
import org.apache.lucene.store.MMapDirectory;
import org.apache.lucene.util.quantization.QuantizedByteVectorValues;

import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

import static org.apache.lucene.util.quantization.QuantizedByteVectorValues.ScalarEncoding.SINGLE_BIT_QUERY_NIBBLE;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyInt;
import static org.mockito.Mockito.doThrow;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

public class Faiss1040ScalarQuantizedKnnVectorsWriterTests extends KNNTestCase {

    private static final int DIMENSION = 128;
    private static final String FIELD_NAME = "test_field";
    // Approximate-threshold values, named for intent (mirrors FaissIT). 0 => never skip (default, always
    // build the graph); -1 => always skip (short-circuits on the threshold value alone); a value above the
    // segment doc count => the segment is below threshold, so skip.
    private static final int ALWAYS_BUILD_VECTOR_DATA_STRUCTURE_THRESHOLD = 0;
    private static final int NEVER_BUILD_VECTOR_DATA_STRUCTURE_THRESHOLD = -1;
    private static final int BELOW_VECTOR_DATA_STRUCTURE_THRESHOLD = 10_000;
    private static final String PARAMETERS_JSON_TEMPLATE = "{"
        + "\"index_description\":\"BHNSW16,Flat\","
        + "\"spaceType\":\"%s\","
        + "\"name\":\"hnsw\","
        + "\"data_type\":\"%s\","
        + "\"parameters\":{"
        + "\"ef_search\":256,"
        + "\"ef_construction\":256,"
        + "\"m\":16,"
        + "\"encoder\":{\"name\":\"sq\",\"bits\":%d}"
        + "}"
        + "}";

    @Mock
    private FlatVectorsWriter flatVectorsWriter;
    @Mock
    private SegmentWriteState segmentWriteState;
    @Mock
    private SegmentInfo segmentInfo;
    @Mock
    private IOFunction<SegmentReadState, FlatVectorsReader> quantizedFlatVectorsReaderSupplier;

    private FlatFieldVectorsWriter<?> mockedFlatFieldVectorsWriter;
    private Faiss1040ScalarQuantizedKnnVectorsWriter objectUnderTest;

    @Override
    public void setUp() throws Exception {
        super.setUp();
        MockitoAnnotations.openMocks(this);
        // Stub flat format that returns the mocked writer/reader — bypasses per-field resolution
        // so this test can focus on the wrapper writer's behavior.
        final KNN1040ScalarQuantizedVectorsFormat stubFlatFormat = mock(KNN1040ScalarQuantizedVectorsFormat.class);
        when(stubFlatFormat.fieldsWriter(any(SegmentWriteState.class))).thenReturn(flatVectorsWriter);
        when(stubFlatFormat.fieldsReader(any(SegmentReadState.class))).thenAnswer(
            invocation -> quantizedFlatVectorsReaderSupplier.apply(invocation.getArgument(0))
        );
        objectUnderTest = new Faiss1040ScalarQuantizedKnnVectorsWriter(
            segmentWriteState,
            fieldInfo -> stubFlatFormat,
            new NativeIndexBuildStrategyFactory(),
            ALWAYS_BUILD_VECTOR_DATA_STRUCTURE_THRESHOLD
        );
        mockedFlatFieldVectorsWriter = mock(FlatFieldVectorsWriter.class);
        Mockito.doNothing().when(mockedFlatFieldVectorsWriter).addValue(Mockito.anyInt(), Mockito.any());
        when(flatVectorsWriter.addField(any())).thenReturn((FlatFieldVectorsWriter) mockedFlatFieldVectorsWriter);

        try {
            java.lang.reflect.Field infoField = SegmentWriteState.class.getDeclaredField("segmentInfo");
            infoField.setAccessible(true);
            infoField.set(segmentWriteState, segmentInfo);
        } catch (Exception ignored) {}
        when(segmentInfo.getVersion()).thenReturn(Version.LATEST);
    }

    // ===================== addField =====================

    /**
     * Test: addField delegates to the underlying flat vectors writer.
     *
     * Expected: flatVectorsWriter.addField(fi) is called exactly once.
     */
    @SneakyThrows
    public void testAddField_thenDelegatesToFlatWriter() {
        final FieldInfo fi = mockFieldInfo(0);
        objectUnderTest.addField(fi);
        verify(flatVectorsWriter).addField(fi);
    }

    /**
     * Test: addField called twice throws IllegalStateException with both field names.
     *
     * Expected: IllegalStateException containing both field names.
     */
    @SneakyThrows
    public void testAddField_calledTwice_thenThrowsIllegalState() {
        final FieldInfo fi1 = mockFieldInfo(0);
        final FieldInfo fi2 = mockFieldInfo(1);
        objectUnderTest.addField(fi1);
        IllegalStateException ex = expectThrows(IllegalStateException.class, () -> objectUnderTest.addField(fi2));
        assertTrue(ex.getMessage().contains(fi1.getName()));
        assertTrue(ex.getMessage().contains(fi2.getName()));
    }

    // ===================== flush (mocked — tests that don't reach openFlatVectorsReader) =====================

    /**
     * Test: flush before any addField() is a no-op — the flat writer is only lazily constructed
     * on the first addField()/mergeOneField(), so nothing to flush and no native build to run.
     */
    @SneakyThrows
    public void testFlush_whenNoFieldAdded_thenNoOp() {
        objectUnderTest.flush(5, null);
        verify(flatVectorsWriter, Mockito.never()).flush(anyInt(), any());
        verify(flatVectorsWriter, Mockito.never()).finish();
        verify(flatVectorsWriter, Mockito.never()).close();
    }

    /**
     * Test: flush passes a non-null sortMap through to the flat writer once a field has been added.
     */
    @SneakyThrows
    public void testFlush_withSortMap_passesThroughToFlatWriter() {
        final FieldInfo fi = mockFieldInfo(0);
        objectUnderTest.addField(fi);
        // Stub the flat reader open so flush() doesn't blow up trying to reflect real files.
        doThrow(new IOException("stop after flat flush")).when(flatVectorsWriter).flush(anyInt(), any());
        final Sorter.DocMap sortMap = mock(Sorter.DocMap.class);
        expectThrows(IOException.class, () -> objectUnderTest.flush(10, sortMap));
        verify(flatVectorsWriter).flush(10, sortMap);
    }

    /**
     * Test: IOException from flatVectorsWriter.flush propagates before native build starts.
     */
    @SneakyThrows
    public void testFlush_whenFlatWriterThrows_thenPropagatesBeforeNativeBuild() {
        final FieldInfo fi = mockFieldInfo(0);
        objectUnderTest.addField(fi);
        doThrow(new IOException("flat flush failed")).when(flatVectorsWriter).flush(anyInt(), any());
        expectThrows(IOException.class, () -> objectUnderTest.flush(5, null));
    }

    // ===================== mergeOneField (mocked — tests that don't reach openFlatVectorsReader) =====================

    /**
     * Test: IOException from flatVectorsWriter.mergeOneField propagates immediately.
     */
    @SneakyThrows
    public void testMergeOneField_whenFlatMergeThrows_thenPropagates() {
        final FieldInfo fi = mockFieldInfo(0);
        doThrow(new IOException("flat merge failed")).when(flatVectorsWriter).mergeOneField(any(), any());
        expectThrows(IOException.class, () -> objectUnderTest.mergeOneField(fi, mock(MergeState.class)));
    }

    // ===================== finish =====================

    /**
     * Test: finish sets the finished flag but does not call flatVectorsWriter.finish()
     * (that's already done in flush/mergeOneField).
     */
    @SneakyThrows
    public void testFinish_thenSetsFinishedFlag() {
        objectUnderTest.finish();
        verify(flatVectorsWriter, Mockito.never()).finish();
    }

    /**
     * Test: finish called twice throws IllegalStateException.
     */
    @SneakyThrows
    public void testFinish_calledTwice_thenThrowsIllegalState() {
        objectUnderTest.finish();
        expectThrows(IllegalStateException.class, () -> objectUnderTest.finish());
    }

    /**
     * Test: finish works even if no field was ever added.
     */
    @SneakyThrows
    public void testFinish_withoutAddField_thenSucceeds() {
        objectUnderTest.finish();
        verify(flatVectorsWriter, Mockito.never()).finish();
    }

    // ===================== close =====================

    /**
     * Test: close delegates to IOUtils.close(flatVectorsWriter).
     */
    @SneakyThrows
    public void testClose_afterAddField_thenClosesFlatWriter() {
        // Under lazy encoding resolution, close() only touches the flat writer if one exists —
        // and one only exists after addField(). Seed a field first.
        final FieldInfo fi = mockFieldInfo(0);
        objectUnderTest.addField(fi);
        objectUnderTest.close();
        verify(flatVectorsWriter).close();
    }

    /**
     * Test: IOException from flatVectorsWriter.close() propagates once a field has been added.
     */
    @SneakyThrows
    public void testClose_whenFlatWriterThrows_thenPropagates() {
        final FieldInfo fi = mockFieldInfo(0);
        objectUnderTest.addField(fi);
        doThrow(new IOException("close failed")).when(flatVectorsWriter).close();
        expectThrows(IOException.class, () -> objectUnderTest.close());
    }

    /**
     * Test: close() without any addField() is a no-op — the flat writer was never constructed.
     */
    @SneakyThrows
    public void testClose_whenNoFieldAdded_thenNoOp() {
        objectUnderTest.close();
        verify(flatVectorsWriter, Mockito.never()).close();
    }

    /**
     * Test: after flush() finished + closed the flat writer inline, a subsequent close() is a
     * no-op — must NOT re-close the writer. Guards the "flat writer done" invariant.
     */
    @SneakyThrows
    public void testClose_afterFlush_thenNoOp() {
        final FieldInfo fi = mockFieldInfo(0);
        objectUnderTest.addField(fi);
        try {
            objectUnderTest.flush(0, null);
        } catch (Exception ignored) {
            // The mocked FieldInfo doesn't wire indexOptions, so the native-build path inside
            // flush() throws — but the flat-writer finish+close (and flatWriterDone flag) run
            // BEFORE that, which is what this test exercises.
        }
        // flush() already closed the writer once — reset to distinguish the second call.
        Mockito.reset(flatVectorsWriter);

        objectUnderTest.close();
        verify(flatVectorsWriter, Mockito.never()).close();
    }

    /**
     * Test: after mergeOneField() finished + closed the flat writer inline, a subsequent
     * close() is a no-op — must NOT re-close the writer.
     */
    @SneakyThrows
    public void testClose_afterMergeOneField_thenNoOp() {
        final FieldInfo fi = mockFieldInfo(0);
        try {
            objectUnderTest.mergeOneField(fi, mock(MergeState.class));
        } catch (Exception ignored) {
            // Mock plumbing may throw during native build — we only care that flatWriterDone
            // is set by the finish+close block that precedes the native build.
        }
        Mockito.reset(flatVectorsWriter);

        objectUnderTest.close();
        verify(flatVectorsWriter, Mockito.never()).close();
    }

    /**
     * Test: calling mergeOneField() after flush() has finished+closed the flat writer must fail
     * loud rather than silently write to a closed writer. The flatWriterDone guard in
     * getOrInitFlatVectorsWriter is the enforcement point.
     */
    @SneakyThrows
    public void testMergeOneField_afterFlush_thenThrowsIllegalState() {
        final FieldInfo fi1 = mockFieldInfo(0);
        objectUnderTest.addField(fi1);
        try {
            objectUnderTest.flush(0, null);
        } catch (Exception ignored) {
            // The mocked FieldInfo doesn't wire indexOptions, so the native-build path inside
            // flush() throws — but the flat-writer finish+close (and flatWriterDone flag) run
            // BEFORE that, which is what this test exercises.
        }

        final FieldInfo fi2 = mockFieldInfo(1);
        IllegalStateException ex = expectThrows(
            IllegalStateException.class,
            () -> objectUnderTest.mergeOneField(fi2, mock(MergeState.class))
        );
        assertTrue("Expected error to mention 'flat writer'; got: " + ex.getMessage(), ex.getMessage().contains("flat writer"));
    }

    /**
     * Test: a second mergeOneField call on the same writer instance must fail loud — the writer
     * only supports a single field, and the flat writer is closed inline after the first merge.
     */
    @SneakyThrows
    public void testMergeOneField_calledTwice_thenThrowsIllegalState() {
        final FieldInfo fi1 = mockFieldInfo(0);
        try {
            objectUnderTest.mergeOneField(fi1, mock(MergeState.class));
        } catch (Exception ignored) {
            // Mock plumbing may throw during native build — flatWriterDone is set beforehand.
        }

        final FieldInfo fi2 = mockFieldInfo(1);
        IllegalStateException ex = expectThrows(
            IllegalStateException.class,
            () -> objectUnderTest.mergeOneField(fi2, mock(MergeState.class))
        );
        assertTrue("Expected error to mention 'flat writer'; got: " + ex.getMessage(), ex.getMessage().contains("flat writer"));
    }

    // ===================== ramBytesUsed =====================

    /**
     * Test: ramBytesUsed without a field returns only SHALLOW_SIZE — no flat writer allocated yet.
     */
    public void testRamBytesUsed_whenNoField_thenShallowOnly() {
        // Sanity: mock is untouched, so the return value doesn't include the flat writer.
        final long ramUsed = objectUnderTest.ramBytesUsed();
        assertTrue("Expected only SHALLOW_SIZE (>0) with no field added, got " + ramUsed, ramUsed > 0);
        verify(flatVectorsWriter, Mockito.never()).ramBytesUsed();
    }

    /**
     * Test: ramBytesUsed with a field includes the field writer's memory usage.
     */
    @SneakyThrows
    public void testRamBytesUsed_whenFieldAdded_thenIncludesFieldWriter() {
        final FieldInfo fi = mockFieldInfo(0);
        when(flatVectorsWriter.ramBytesUsed()).thenReturn(100L);
        when(mockedFlatFieldVectorsWriter.ramBytesUsed()).thenReturn(50L);
        objectUnderTest.addField(fi);
        assertTrue(objectUnderTest.ramBytesUsed() > 150L);
    }

    // ===================== integration: real flush =====================

    /**
     * Test: ingest 345 real 128-dim vectors, flush, and verify flat vectors are readable.
     * Uses real Lucene flat file I/O and real JNI native HNSW graph build (no mocks).
     */
    @SneakyThrows
    public void testFlush_whenRealVectorsIngested_thenFlatVectorsWrittenCorrectly() {
        final int numVectors = 345;
        final float[][] vectors = generateRandomVectors(numVectors, DIMENSION);

        try (org.apache.lucene.store.Directory directory = newDirectory()) {
            final SegmentWriteState writeState = createWriteState(directory, "_0", numVectors);
            final FieldInfo fi = createRealFieldInfo();
            final Faiss1040ScalarQuantizedKnnVectorsFormat format = new Faiss1040ScalarQuantizedKnnVectorsFormat();

            try (KnnVectorsWriter knnWriter = format.fieldsWriter(writeState)) {
                KnnFieldVectorsWriter<float[]> fw = (KnnFieldVectorsWriter<float[]>) knnWriter.addField(fi);
                for (int i = 0; i < numVectors; i++) {
                    fw.addValue(i, vectors[i]);
                }
                knnWriter.flush(numVectors, null);
                knnWriter.finish();
            }

            verifyVectorsReadable(format, directory, writeState, fi, vectors, numVectors);
        }
    }

    // ===================== integration: real merge =====================

    /**
     * Test: merge 3 segments of 150 vectors each, verify all 450 vectors are readable.
     * Uses real Lucene flat file I/O and real JNI native HNSW graph build (no mocks).
     */
    @SneakyThrows
    public void testMergeOneField_when3SegmentsMerged_thenAllVectorsReadable() {
        final int numSegments = 3;
        final int vectorsPerSegment = 150;
        final int totalVectors = numSegments * vectorsPerSegment;

        final float[][][] segmentVectors = new float[numSegments][][];
        for (int s = 0; s < numSegments; s++) {
            segmentVectors[s] = generateRandomVectors(vectorsPerSegment, DIMENSION);
        }

        final FieldInfo fi = createRealFieldInfo();
        final FieldInfos fieldInfos = new FieldInfos(new FieldInfo[] { fi });
        final Faiss1040ScalarQuantizedKnnVectorsFormat format = new Faiss1040ScalarQuantizedKnnVectorsFormat();

        try (org.apache.lucene.store.Directory directory = newDirectory()) {
            // Step 1: Create 3 segments by flushing vectors
            final SegmentInfo[] segInfos = new SegmentInfo[numSegments];
            final KnnVectorsReader[] readers = new KnnVectorsReader[numSegments];

            for (int s = 0; s < numSegments; s++) {
                segInfos[s] = createSegmentInfo(directory, "_" + s, vectorsPerSegment);
                final SegmentWriteState ws = new SegmentWriteState(
                    InfoStream.NO_OUTPUT,
                    directory,
                    segInfos[s],
                    fieldInfos,
                    null,
                    IOContext.DEFAULT,
                    FIELD_NAME
                );

                try (KnnVectorsWriter knnWriter = format.fieldsWriter(ws)) {
                    KnnFieldVectorsWriter<float[]> fw = (KnnFieldVectorsWriter<float[]>) knnWriter.addField(fi);
                    for (int i = 0; i < vectorsPerSegment; i++) {
                        fw.addValue(i, segmentVectors[s][i]);
                    }
                    knnWriter.flush(vectorsPerSegment, null);
                    knnWriter.finish();
                }

                readers[s] = format.fieldsReader(new SegmentReadState(directory, segInfos[s], fieldInfos, IOContext.DEFAULT, FIELD_NAME));
            }

            // Step 2: Build MergeState
            final SegmentInfo mergedSegInfo = createSegmentInfo(directory, "_merged", totalVectors);
            final MergeState mergeState = newMergeState(mergedSegInfo, fieldInfos, readers, vectorsPerSegment);

            // Step 3: Merge
            final SegmentWriteState mergedWriteState = new SegmentWriteState(
                InfoStream.NO_OUTPUT,
                directory,
                mergedSegInfo,
                fieldInfos,
                null,
                IOContext.DEFAULT,
                FIELD_NAME
            );

            try (KnnVectorsWriter mergedWriter = format.fieldsWriter(mergedWriteState)) {
                mergedWriter.mergeOneField(fi, mergeState);
                mergedWriter.finish();
            }

            for (KnnVectorsReader reader : readers) {
                reader.close();
            }

            // Step 4: Verify all vectors
            final float[][] allVectors = new float[totalVectors][];
            for (int s = 0; s < numSegments; s++) {
                System.arraycopy(segmentVectors[s], 0, allVectors, s * vectorsPerSegment, vectorsPerSegment);
            }
            verifyVectorsReadable(format, directory, mergedWriteState, fi, allVectors, totalVectors);
        }
    }

    // ===================== merge with empty vectors (bug #3379) =====================

    /**
     * Reproduces bug #3379: mergeOneField should not crash when the flat reader returns
     * zero-size FloatVectorValues (as happens when all docs with the vector field are deleted
     * in a segment). Before the fix, this throws IOException caused by NoSuchFieldException.
     */
    @SneakyThrows
    public void testMergeOneField_whenFlatReaderReturnsEmptyVectors_thenSkipsNativeBuild() {
        final FieldInfo fi = createRealFieldInfo();

        // Mock a FlatVectorsReader that returns empty FloatVectorValues (size == 0)
        final FlatVectorsReader mockFlatReader = mock(FlatVectorsReader.class);
        final FloatVectorValues emptyFloatValues = mock(FloatVectorValues.class);
        when(emptyFloatValues.size()).thenReturn(0);
        when(mockFlatReader.getFloatVectorValues(FIELD_NAME)).thenReturn(emptyFloatValues);

        // Wire the supplier to return our mock reader
        when(quantizedFlatVectorsReaderSupplier.apply(any())).thenReturn(mockFlatReader);

        // We need a real segmentWriteState for openFlatVectorsReader
        try (org.apache.lucene.store.Directory directory = newDirectory()) {
            final FieldInfos fieldInfos = new FieldInfos(new FieldInfo[] { fi });
            final SegmentInfo segInfo = createSegmentInfo(directory, "_merge0", 0);
            final SegmentWriteState realWriteState = new SegmentWriteState(
                InfoStream.NO_OUTPUT,
                directory,
                segInfo,
                fieldInfos,
                null,
                IOContext.DEFAULT,
                FIELD_NAME
            );

            final KNN1040ScalarQuantizedVectorsFormat stubFlatFormat = mock(KNN1040ScalarQuantizedVectorsFormat.class);
            when(stubFlatFormat.fieldsWriter(any(SegmentWriteState.class))).thenReturn(flatVectorsWriter);
            when(stubFlatFormat.fieldsReader(any(SegmentReadState.class))).thenAnswer(
                invocation -> quantizedFlatVectorsReaderSupplier.apply(invocation.getArgument(0))
            );
            Faiss1040ScalarQuantizedKnnVectorsWriter writer = new Faiss1040ScalarQuantizedKnnVectorsWriter(
                realWriteState,
                fieldInfo -> stubFlatFormat,
                new NativeIndexBuildStrategyFactory(),
                ALWAYS_BUILD_VECTOR_DATA_STRUCTURE_THRESHOLD
            );

            // mergeOneField should complete without error — the empty vectors should be skipped
            writer.mergeOneField(fi, mock(MergeState.class));
        }
    }

    /**
     * Reproduces the reader-side failure left after #3381: Lucene requests vector values from each
     * input segment before the merged-output empty guard runs. A vectorless input segment must not
     * fail quantized-value extraction while it is merged with a segment containing vectors.
     */
    @SneakyThrows
    public void testMergeOneField_whenInputSegmentHasNoVectors_thenSucceeds() {
        final int vectorsPerSegment = 150;
        final int vectorlessSegmentDocs = 1;
        final float[][] vectors = generateRandomVectors(vectorsPerSegment, DIMENSION);
        final FieldInfo fi = createRealFieldInfo();
        final FieldInfos fieldInfos = new FieldInfos(new FieldInfo[] { fi });
        final Faiss1040ScalarQuantizedKnnVectorsFormat format = new Faiss1040ScalarQuantizedKnnVectorsFormat();
        final Lucene104ScalarQuantizedVectorsFormat luceneSqFormat = new Lucene104ScalarQuantizedVectorsFormat(SINGLE_BIT_QUERY_NIBBLE);

        try (Directory directory = newDirectory()) {
            final SegmentInfo vectorSegmentInfo = createSegmentInfo(directory, "_0", vectorsPerSegment);
            final SegmentWriteState vectorWriteState = new SegmentWriteState(
                InfoStream.NO_OUTPUT,
                directory,
                vectorSegmentInfo,
                fieldInfos,
                null,
                IOContext.DEFAULT,
                FIELD_NAME
            );

            try (KnnVectorsWriter writer = format.fieldsWriter(vectorWriteState)) {
                KnnFieldVectorsWriter<float[]> fieldWriter = (KnnFieldVectorsWriter<float[]>) writer.addField(fi);
                for (int i = 0; i < vectorsPerSegment; i++) {
                    fieldWriter.addValue(i, vectors[i]);
                }
                writer.flush(vectorsPerSegment, null);
                writer.finish();
            }

            final SegmentInfo emptySegmentInfo = createSegmentInfo(directory, "_1", vectorlessSegmentDocs);
            final SegmentWriteState emptyWriteState = new SegmentWriteState(
                InfoStream.NO_OUTPUT,
                directory,
                emptySegmentInfo,
                fieldInfos,
                null,
                IOContext.DEFAULT,
                FIELD_NAME
            );
            writeEmptyScalarQuantizedSegment(luceneSqFormat, emptyWriteState, fi);

            final SegmentReadState emptyReadState = new SegmentReadState(
                directory,
                emptySegmentInfo,
                fieldInfos,
                IOContext.DEFAULT,
                FIELD_NAME
            );
            try (KnnVectorsReader emptySegmentReader = format.fieldsReader(emptyReadState)) {
                final FloatVectorValues emptyValues = emptySegmentReader.getFloatVectorValues(FIELD_NAME);
                assertNotNull(emptyValues);
                assertTrue(emptyValues instanceof ScalarQuantizedFloatVectorValues);
                assertEquals(0, emptyValues.size());
                assertNull(((ScalarQuantizedFloatVectorValues) emptyValues).getQuantizedVectorValues());
                ((Faiss1040ScalarQuantizedKnnVectorsReader) emptySegmentReader).warmUp(FIELD_NAME);
            }

            try (
                KnnVectorsReader vectorSegmentReader = format.fieldsReader(
                    new SegmentReadState(directory, vectorSegmentInfo, fieldInfos, IOContext.DEFAULT, FIELD_NAME)
                );
                KnnVectorsReader emptySegmentReader = format.fieldsReader(emptyReadState)
            ) {
                final SegmentInfo mergedSegmentInfo = createSegmentInfo(directory, "_merged", vectorsPerSegment + vectorlessSegmentDocs);
                final MergeState mergeState = new MergeState(
                    new MergeState.DocMap[] { docID -> docID, docID -> vectorsPerSegment + docID },
                    mergedSegmentInfo,
                    fieldInfos,
                    null,
                    null,
                    null,
                    null,
                    new FieldInfos[] { fieldInfos, fieldInfos },
                    new org.apache.lucene.util.Bits[2],
                    null,
                    null,
                    new KnnVectorsReader[] { vectorSegmentReader, emptySegmentReader },
                    new int[] { vectorsPerSegment, vectorlessSegmentDocs },
                    InfoStream.NO_OUTPUT,
                    Runnable::run,
                    false,
                    null
                );
                final SegmentWriteState mergedWriteState = new SegmentWriteState(
                    InfoStream.NO_OUTPUT,
                    directory,
                    mergedSegmentInfo,
                    fieldInfos,
                    null,
                    IOContext.DEFAULT,
                    FIELD_NAME
                );

                try (KnnVectorsWriter mergedWriter = format.fieldsWriter(mergedWriteState)) {
                    mergedWriter.mergeOneField(fi, mergeState);
                    mergedWriter.finish();
                }

                verifyVectorsReadable(format, directory, mergedWriteState, fi, vectors, vectorsPerSegment);
            }
        }
    }

    // ===================== approximate threshold: graph-skip on flush/merge =====================

    /**
     * Below-threshold flush skips the native graph build (no .faiss) while the flat .vec/.veq byte sources
     * are still written and readable. Covered for both a threshold above the doc count and the -1
     * (always-skip) sentinel, which short-circuits on the threshold value alone.
     */
    @SneakyThrows
    public void testFlush_whenBelowApproximateThreshold_thenSkipsGraphButWritesFlatVectors() {
        assertFlushSkipsGraphButWritesFlatVectors(BELOW_VECTOR_DATA_STRUCTURE_THRESHOLD);
    }

    @SneakyThrows
    public void testFlush_whenAlwaysSkipThreshold_thenSkipsGraphButWritesFlatVectors() {
        assertFlushSkipsGraphButWritesFlatVectors(NEVER_BUILD_VECTOR_DATA_STRUCTURE_THRESHOLD);
    }

    /**
     * At the default threshold (0 => never skip), an SQ x32 segment must still build the native graph AND
     * write the flat vectors, and the built graph must be searchable. Guards that the plumbing does not
     * accidentally skip in the default configuration.
     */
    @SneakyThrows
    public void testFlush_whenDefaultThreshold_thenBuildsGraph() {
        final int numVectors = 3;
        final float[][] vectors = generateRandomVectors(numVectors, DIMENSION);

        try (org.apache.lucene.store.Directory directory = newDirectory()) {
            final SegmentWriteState writeState = createWriteState(directory, "_0", numVectors);
            final FieldInfo fi = createRealFieldInfo();
            final Faiss1040ScalarQuantizedKnnVectorsFormat format = new Faiss1040ScalarQuantizedKnnVectorsFormat(
                ALWAYS_BUILD_VECTOR_DATA_STRUCTURE_THRESHOLD,
                new NativeIndexBuildStrategyFactory()
            );

            flushVectors(format, writeState, fi, vectors);

            final List<String> files = Arrays.asList(directory.listAll());
            assertTrue("Default-threshold SQ segment must build a .faiss graph file. Files: " + files, hasFaissFile(files));
            assertTrue(".vec must be written. Files: " + files, files.stream().anyMatch(f -> f.endsWith(".vec")));
            assertTrue(".veq quantized codes must be written. Files: " + files, files.stream().anyMatch(f -> f.endsWith(".veq")));
            verifyVectorsReadable(format, directory, writeState, fi, vectors, numVectors);
            // The segment's vectors must be scoreable, not just present on disk.
            assertSegmentScoreable(format, directory, writeState, fi, vectors[0], numVectors);
        }
    }

    // ===================== 1-bit graph for multi-bit fields =====================

    /**
     * A 2/4-bit field's native graph must be built from 1-bit codes, the same codes a 1-bit field stores, on both
     * flush and merge. The .veq keeps the field's own bit width and no 1-bit files are persisted. The build
     * strategy is stubbed to capture its input, so this runs without the native library.
     */
    @SneakyThrows
    public void testFlushAndMerge_whenMultiBitField_thenGraphBuiltFromOneBitCodes() {
        final int numVectors = 6;
        final float[][] vectors = generateRandomVectors(numVectors, DIMENSION);
        final List<byte[]> oneBitFieldCodes = new ArrayList<>();
        final List<String> oneBitFieldFiles;
        try (Directory directory = newDirectory()) {
            final FieldInfo oneBitField = createRealFieldInfo(1, VectorDataType.FLOAT, VectorSimilarityFunction.EUCLIDEAN);
            flushCapturingGraphCodes(directory, "_0", oneBitField, vectors, oneBitFieldCodes);
            oneBitFieldFiles = segmentFiles(directory, "_0");
        }

        for (int bits : new int[] { 2, 4 }) {
            final FieldInfo fi = createRealFieldInfo(bits, VectorDataType.FLOAT, VectorSimilarityFunction.EUCLIDEAN);
            final FieldInfos fieldInfos = new FieldInfos(new FieldInfo[] { fi });
            try (Directory directory = newDirectory()) {
                // Flush: the graph input equals the 1-bit field's stored codes.
                final List<byte[]> flushCodes = new ArrayList<>();
                final SegmentWriteState seg0 = flushCapturingGraphCodes(directory, "_0", fi, vectors, flushCodes);
                assertEquals(oneBitFieldCodes.size(), flushCodes.size());
                for (int ord = 0; ord < numVectors; ord++) {
                    assertArrayEquals("bits=" + bits + " ord=" + ord, oneBitFieldCodes.get(ord), flushCodes.get(ord));
                }
                assertEquals("bits=" + bits + ": no 1-bit files may be persisted", oneBitFieldFiles, segmentFiles(directory, "_0"));

                // Merge: the graph input is 1-bit for every merged vector.
                final SegmentWriteState seg1 = flushCapturingGraphCodes(directory, "_1", fi, vectors, new ArrayList<>());
                final Faiss1040ScalarQuantizedKnnVectorsFormat sourceFormat = new Faiss1040ScalarQuantizedKnnVectorsFormat(
                    NEVER_BUILD_VECTOR_DATA_STRUCTURE_THRESHOLD,
                    new NativeIndexBuildStrategyFactory()
                );
                final List<byte[]> mergeCodes = new ArrayList<>();
                final SegmentWriteState merged = createWriteState(directory, "_merged", 2 * numVectors);
                try (
                    KnnVectorsReader reader0 = sourceFormat.fieldsReader(readState(directory, seg0, fieldInfos));
                    KnnVectorsReader reader1 = sourceFormat.fieldsReader(readState(directory, seg1, fieldInfos));
                    KnnVectorsWriter mergedWriter = new Faiss1040ScalarQuantizedKnnVectorsFormat(
                        ALWAYS_BUILD_VECTOR_DATA_STRUCTURE_THRESHOLD,
                        capturingGraphCodesFactory(mergeCodes)
                    ).fieldsWriter(merged)
                ) {
                    final KnnVectorsReader[] readers = { reader0, reader1 };
                    mergedWriter.mergeOneField(fi, newMergeState(merged.segmentInfo, fieldInfos, readers, numVectors));
                    mergedWriter.finish();
                }
                assertEquals(2 * numVectors, mergeCodes.size());
                for (byte[] code : mergeCodes) {
                    assertEquals(oneBitFieldCodes.get(0).length, code.length);
                }

                // The stored codes keep the field's own width; only the graph input was 1-bit.
                try (KnnVectorsReader mergedReader = sourceFormat.fieldsReader(readState(directory, merged, fieldInfos))) {
                    final ScalarQuantizedFloatVectorValues stored = (ScalarQuantizedFloatVectorValues) mergedReader.getFloatVectorValues(
                        FIELD_NAME
                    );
                    assertEquals(ScalarEncodingResolver.forDocBits(bits), stored.getQuantizedVectorValues().getScalarEncoding());
                }
            }
        }
    }

    /**
     * End to end with the native library: 2/4-bit float and 4-bit half_float fields get a 1-bit graph whose .faiss
     * file holds no vectors. The graph is searchable with the stored codes, and with the full-precision flag on it
     * is searched with the raw vectors, which for half_float must be scored as FP16, not misread as fp32.
     */
    public void testSearch_whenMultiBitField_thenOneBitGraphSearchesStoredCodesAndFullPrecision() {
        assertOneBitGraphSearch(2, VectorDataType.FLOAT);
        assertOneBitGraphSearch(4, VectorDataType.FLOAT);
        assertOneBitGraphSearch(4, VectorDataType.HALF_FLOAT);
    }

    @SneakyThrows
    private void assertOneBitGraphSearch(int bits, VectorDataType dataType) {
        final String label = "bits=" + bits + " " + dataType.getValue();
        final int numVectors = 50;
        final int k = 10;
        final float[][] vectors = generateRandomVectors(numVectors, DIMENSION);
        final FieldInfo fi = createRealFieldInfo(bits, dataType, VectorSimilarityFunction.EUCLIDEAN);
        final Faiss1040ScalarQuantizedKnnVectorsFormat format = dataType == VectorDataType.HALF_FLOAT
            ? new Faiss1040HalfFloatScalarQuantizedKnnVectorsFormat(
                ALWAYS_BUILD_VECTOR_DATA_STRUCTURE_THRESHOLD,
                new NativeIndexBuildStrategyFactory()
            )
            : new Faiss1040ScalarQuantizedKnnVectorsFormat(
                ALWAYS_BUILD_VECTOR_DATA_STRUCTURE_THRESHOLD,
                new NativeIndexBuildStrategyFactory()
            );

        // MMap, so half_float raw vectors are exposed as memory segments: the case where FP16 could be read as fp32.
        try (Directory directory = new MMapDirectory(createTempDir())) {
            final SegmentWriteState writeState = createWriteState(directory, "_0", numVectors);
            flushVectors(format, writeState, fi, vectors);
            writeState.segmentInfo.setFiles(Set.copyOf(segmentFiles(directory, "_0")));

            final String faissFile = segmentFiles(directory, "_0").stream().filter(f -> f.endsWith(".faiss")).findFirst().orElseThrow();
            try (IndexInput input = directory.openInput(faissFile, IOContext.DEFAULT)) {
                final FaissIndex graph = ((FaissIdMapIndex) FaissIndex.load(input)).getNestedIndex();
                assertNull(label + ": .faiss must hold only the graph, not the 1-bit codes", ((FaissBinaryHnswIndex) graph).getStorage());
            }

            try (KnnVectorsReader reader = format.fieldsReader(readState(directory, writeState, new FieldInfos(new FieldInfo[] { fi })))) {
                for (int doc = 0; doc < numVectors; doc++) {
                    final int target = doc;
                    assertTrue(
                        label + ": doc " + doc + " must be in its own top " + k,
                        Arrays.stream(search(reader, vectors[doc], k, numVectors)).anyMatch(hit -> hit.doc == target)
                    );
                }

                setFullPrecisionSearch(true);
                try {
                    for (int doc = 0; doc < numVectors; doc++) {
                        final ScoreDoc top = search(reader, vectors[doc], k, numVectors)[0];
                        assertEquals(label + ": full-precision top hit", doc, top.doc);
                        // L2 score of a vector against itself is 1 / (1 + 0); half_float only loses FP16 rounding.
                        assertEquals(label + ": full-precision self score", 1f, top.score, 1e-3f);
                    }
                } finally {
                    setFullPrecisionSearch(false);
                }
            }
        }
    }

    /** Flushes one segment through a writer whose graph build only records the codes it is handed. */
    private SegmentWriteState flushCapturingGraphCodes(
        Directory directory,
        String segName,
        FieldInfo fi,
        float[][] vectors,
        List<byte[]> codes
    ) throws IOException {
        final SegmentWriteState writeState = createWriteState(directory, segName, vectors.length);
        flushVectors(
            new Faiss1040ScalarQuantizedKnnVectorsFormat(ALWAYS_BUILD_VECTOR_DATA_STRUCTURE_THRESHOLD, capturingGraphCodesFactory(codes)),
            writeState,
            fi,
            vectors
        );
        return writeState;
    }

    private static NativeIndexBuildStrategyFactory capturingGraphCodesFactory(List<byte[]> codes) throws IOException {
        final NativeIndexBuildStrategy strategy = params -> {
            final QuantizedByteVectorValues values = params.getQuantizedByteVectorValues();
            assertEquals(SINGLE_BIT_QUERY_NIBBLE, values.getScalarEncoding());
            for (int ord = 0; ord < values.size(); ord++) {
                codes.add(values.vectorValue(ord).clone());
            }
        };
        final NativeIndexBuildStrategyFactory factory = mock(NativeIndexBuildStrategyFactory.class);
        when(factory.getBuildStrategy(any(), anyInt(), any())).thenReturn(strategy);
        return factory;
    }

    private static SegmentReadState readState(Directory directory, SegmentWriteState writeState, FieldInfos fieldInfos) {
        return new SegmentReadState(directory, writeState.segmentInfo, fieldInfos, IOContext.DEFAULT, FIELD_NAME);
    }

    private static List<String> segmentFiles(Directory directory, String segName) throws IOException {
        return Arrays.stream(directory.listAll()).filter(f -> belongsToSegment(f, segName)).toList();
    }

    private static ScoreDoc[] search(KnnVectorsReader reader, float[] query, int k, int numDocs) throws IOException {
        final TopKnnCollector collector = new TopKnnCollector(k, Integer.MAX_VALUE, KnnSearchStrategy.Hnsw.DEFAULT);
        reader.search(FIELD_NAME, query, collector, AcceptDocs.fromLiveDocs(null, numDocs));
        return collector.topDocs().scoreDocs;
    }

    private static void setFullPrecisionSearch(boolean enabled) {
        final Settings settings = Settings.builder()
            .put(KNNFeatureFlags.KNN_FAISS_SQ_FULL_PRECISION_SEARCH_ENABLED_SETTING.getKey(), enabled)
            .build();
        KNNFeatureFlags.initialize(new ClusterSettings(settings, Set.copyOf(KNNFeatureFlags.getFeatureFlags())));
    }

    // Merge combinations. mergeOneField reads only the flat .vec/.veq from the source segments (never the
    // source .faiss), so source segments may be graph-backed or graph-less independently. Each source's
    // per-segment threshold decides whether it built a graph; the merge threshold decides the merged segment.
    // In every case the merged flat vectors must remain readable.

    /** graph + graph -> merge below threshold: merged segment skips the graph. */
    @SneakyThrows
    public void testMergeOneField_whenGraphBackedSourcesMergedBelowThreshold_thenMergedSkipsGraph() {
        assertMergeGraphOutcome(
            new int[] { ALWAYS_BUILD_VECTOR_DATA_STRUCTURE_THRESHOLD, ALWAYS_BUILD_VECTOR_DATA_STRUCTURE_THRESHOLD },
            BELOW_VECTOR_DATA_STRUCTURE_THRESHOLD,
            false
        );
    }

    /** no-graph + no-graph -> merge below threshold: merged segment skips the graph. */
    @SneakyThrows
    public void testMergeOneField_whenGraphlessSourcesMergedBelowThreshold_thenMergedSkipsGraph() {
        assertMergeGraphOutcome(
            new int[] { NEVER_BUILD_VECTOR_DATA_STRUCTURE_THRESHOLD, NEVER_BUILD_VECTOR_DATA_STRUCTURE_THRESHOLD },
            BELOW_VECTOR_DATA_STRUCTURE_THRESHOLD,
            false
        );
    }

    /** no-graph + no-graph -> merge at default threshold: merged segment builds the graph. */
    @SneakyThrows
    public void testMergeOneField_whenGraphlessSourcesMergedAtDefault_thenMergedBuildsGraph() {
        assertMergeGraphOutcome(
            new int[] { NEVER_BUILD_VECTOR_DATA_STRUCTURE_THRESHOLD, NEVER_BUILD_VECTOR_DATA_STRUCTURE_THRESHOLD },
            ALWAYS_BUILD_VECTOR_DATA_STRUCTURE_THRESHOLD,
            true
        );
    }

    /** mixed (graph + no-graph) -> merge at default threshold: merged segment builds the graph. */
    @SneakyThrows
    public void testMergeOneField_whenMixedSourcesMergedAtDefault_thenMergedBuildsGraph() {
        assertMergeGraphOutcome(
            new int[] { ALWAYS_BUILD_VECTOR_DATA_STRUCTURE_THRESHOLD, NEVER_BUILD_VECTOR_DATA_STRUCTURE_THRESHOLD },
            ALWAYS_BUILD_VECTOR_DATA_STRUCTURE_THRESHOLD,
            true
        );
    }

    /** mixed (graph + no-graph) -> merge below threshold: merged segment skips the graph. */
    @SneakyThrows
    public void testMergeOneField_whenMixedSourcesMergedBelowThreshold_thenMergedSkipsGraph() {
        assertMergeGraphOutcome(
            new int[] { ALWAYS_BUILD_VECTOR_DATA_STRUCTURE_THRESHOLD, NEVER_BUILD_VECTOR_DATA_STRUCTURE_THRESHOLD },
            BELOW_VECTOR_DATA_STRUCTURE_THRESHOLD,
            false
        );
    }

    // ===================== helpers =====================

    private void writeEmptyScalarQuantizedSegment(
        Lucene104ScalarQuantizedVectorsFormat format,
        SegmentWriteState writeState,
        FieldInfo fieldInfo
    ) throws IOException {
        try (KnnVectorsWriter writer = format.fieldsWriter(writeState)) {
            writer.addField(fieldInfo);
            writer.flush(writeState.segmentInfo.maxDoc(), null);
            writer.finish();
        }
    }

    /** True if any file is a native Faiss graph file (.faiss, or .faissc when using compound files). */
    private static boolean hasFaissFile(List<String> files) {
        return files.stream().anyMatch(f -> f.endsWith(".faiss") || f.endsWith(".faissc"));
    }

    /**
     * True if a file belongs to the named segment. Lucene names segment files "{segment}_...", so match on
     * the "{segment}_" prefix rather than a substring (e.g. "_1" would otherwise match "_0_165...").
     */
    private static boolean belongsToSegment(String file, String segmentName) {
        return file.startsWith(segmentName + "_");
    }

    /** True if a native Faiss graph file exists for the named segment. */
    private static boolean hasFaissFileForSegment(List<String> files, String segmentName) {
        return files.stream().anyMatch(f -> (f.endsWith(".faiss") || f.endsWith(".faissc")) && belongsToSegment(f, segmentName));
    }

    /** Writes vectors through the format's writer for a single segment (flush path). */
    @SneakyThrows
    private void flushVectors(
        Faiss1040ScalarQuantizedKnnVectorsFormat format,
        SegmentWriteState writeState,
        FieldInfo fi,
        float[][] vectors
    ) {
        try (KnnVectorsWriter knnWriter = format.fieldsWriter(writeState)) {
            @SuppressWarnings("unchecked")
            KnnFieldVectorsWriter<float[]> fw = (KnnFieldVectorsWriter<float[]>) knnWriter.addField(fi);
            for (int i = 0; i < vectors.length; i++) {
                fw.addValue(i, vectors[i]);
            }
            knnWriter.flush(vectors.length, null);
            knnWriter.finish();
        }
    }

    /**
     * Below-threshold flush at the given threshold must skip the native graph build (no .faiss) while the
     * flat .vec/.veq byte sources are still written and readable.
     */
    @SneakyThrows
    private void assertFlushSkipsGraphButWritesFlatVectors(int threshold) {
        final int numVectors = 3; // below any positive threshold used here; -1 always skips
        final float[][] vectors = generateRandomVectors(numVectors, DIMENSION);

        try (org.apache.lucene.store.Directory directory = newDirectory()) {
            final SegmentWriteState writeState = createWriteState(directory, "_0", numVectors);
            final FieldInfo fi = createRealFieldInfo();
            final Faiss1040ScalarQuantizedKnnVectorsFormat format = new Faiss1040ScalarQuantizedKnnVectorsFormat(
                threshold,
                new NativeIndexBuildStrategyFactory()
            );

            flushVectors(format, writeState, fi, vectors);

            final List<String> files = Arrays.asList(directory.listAll());
            assertFalse(
                "Below-threshold SQ segment must not write a .faiss graph file (threshold=" + threshold + "). Files: " + files,
                hasFaissFile(files)
            );
            // Flat vectors must survive the skip so exact search can score against them.
            assertTrue(".vec must be written. Files: " + files, files.stream().anyMatch(f -> f.endsWith(".vec")));
            assertTrue(".veq quantized codes must be written. Files: " + files, files.stream().anyMatch(f -> f.endsWith(".veq")));
            verifyVectorsReadable(format, directory, writeState, fi, vectors, numVectors);
        }
    }

    /**
     * Proves the written segment's vectors are scoreable (not merely present on disk) by obtaining a
     * RandomVectorScorer from the flat reader over the .veq codes and scoring every doc. This is the
     * searchability signal available at the writer/component layer: the codec reader's full search() needs
     * the memory-optimized native searcher (warmup + a loaded .faiss), and the graph-less exact-search
     * fallback is a KNNWeight/ExactSearcher path, both of which are exercised end-to-end at the integ layer
     * (Compression32XIT). Works for graph-backed and graph-less segments alike.
     */
    @SneakyThrows
    private void assertSegmentScoreable(
        Faiss1040ScalarQuantizedKnnVectorsFormat format,
        org.apache.lucene.store.Directory directory,
        SegmentWriteState writeState,
        FieldInfo fi,
        float[] query,
        int numDocs
    ) {
        final SegmentReadState readState = new SegmentReadState(
            directory,
            writeState.segmentInfo,
            new FieldInfos(new FieldInfo[] { fi }),
            IOContext.DEFAULT,
            FIELD_NAME
        );
        try (KnnVectorsReader knnReader = format.fieldsReader(readState)) {
            final FlatVectorsReader flatReader = ((Faiss1040ScalarQuantizedKnnVectorsReader) knnReader).getFlatVectorsReader();
            final RandomVectorScorer scorer = flatReader.getRandomVectorScorer(FIELD_NAME, query);
            assertNotNull("Flat reader must provide a scorer over the .veq codes", scorer);
            for (int doc = 0; doc < numDocs; doc++) {
                final float score = scorer.score(doc);
                assertTrue("Score for doc " + doc + " must be finite", Float.isFinite(score));
            }
        }
    }

    /**
     * Builds N source segments (one per entry in {@code sourceThresholds}, each deciding whether that source
     * builds its graph), asserts each source's flat files are present before merging, merges them with a
     * writer configured at {@code mergeThreshold}, then asserts whether the merged segment built a graph and
     * that all merged vectors are readable. mergeOneField reads only the flat files, so graph-less sources
     * merge fine.
     */
    @SneakyThrows
    private void assertMergeGraphOutcome(int[] sourceThresholds, int mergeThreshold, boolean expectMergedGraph) {
        final int numSegments = sourceThresholds.length;
        final int vectorsPerSegment = 3;
        final int totalVectors = numSegments * vectorsPerSegment;

        final float[][][] segmentVectors = new float[numSegments][][];
        for (int s = 0; s < numSegments; s++) {
            segmentVectors[s] = generateRandomVectors(vectorsPerSegment, DIMENSION);
        }

        final FieldInfo fi = createRealFieldInfo();
        final FieldInfos fieldInfos = new FieldInfos(new FieldInfo[] { fi });
        final Faiss1040ScalarQuantizedKnnVectorsFormat mergeFormat = new Faiss1040ScalarQuantizedKnnVectorsFormat(
            mergeThreshold,
            new NativeIndexBuildStrategyFactory()
        );

        try (org.apache.lucene.store.Directory directory = newDirectory()) {
            final SegmentInfo[] segInfos = new SegmentInfo[numSegments];
            final KnnVectorsReader[] readers = new KnnVectorsReader[numSegments];

            for (int s = 0; s < numSegments; s++) {
                final String segName = "_" + s;
                segInfos[s] = createSegmentInfo(directory, segName, vectorsPerSegment);
                final SegmentWriteState ws = new SegmentWriteState(
                    InfoStream.NO_OUTPUT,
                    directory,
                    segInfos[s],
                    fieldInfos,
                    null,
                    IOContext.DEFAULT,
                    FIELD_NAME
                );
                final Faiss1040ScalarQuantizedKnnVectorsFormat sourceFormat = new Faiss1040ScalarQuantizedKnnVectorsFormat(
                    sourceThresholds[s],
                    new NativeIndexBuildStrategyFactory()
                );
                flushVectors(sourceFormat, ws, fi, segmentVectors[s]);

                // Verify the source segment is reliable to merge: its flat vectors must exist, and its graph
                // must match the source threshold (built when not skipped, absent when skipped).
                final List<String> sourceFiles = Arrays.asList(directory.listAll());
                assertTrue(
                    "Source segment " + segName + " must have .vec before merge. Files: " + sourceFiles,
                    sourceFiles.stream().anyMatch(f -> f.endsWith(".vec") && belongsToSegment(f, segName))
                );
                assertTrue(
                    "Source segment " + segName + " must have .veq before merge. Files: " + sourceFiles,
                    sourceFiles.stream().anyMatch(f -> f.endsWith(".veq") && belongsToSegment(f, segName))
                );
                final boolean sourceBuiltGraph = sourceThresholds[s] == ALWAYS_BUILD_VECTOR_DATA_STRUCTURE_THRESHOLD;
                assertEquals(
                    "Source segment " + segName + " graph presence must match its threshold. Files: " + sourceFiles,
                    sourceBuiltGraph,
                    hasFaissFileForSegment(sourceFiles, segName)
                );

                readers[s] = sourceFormat.fieldsReader(
                    new SegmentReadState(directory, segInfos[s], fieldInfos, IOContext.DEFAULT, FIELD_NAME)
                );
            }

            final SegmentInfo mergedSegInfo = createSegmentInfo(directory, "_merged", totalVectors);
            final MergeState mergeState = newMergeState(mergedSegInfo, fieldInfos, readers, vectorsPerSegment);

            final SegmentWriteState mergedWriteState = new SegmentWriteState(
                InfoStream.NO_OUTPUT,
                directory,
                mergedSegInfo,
                fieldInfos,
                null,
                IOContext.DEFAULT,
                FIELD_NAME
            );

            try (KnnVectorsWriter mergedWriter = mergeFormat.fieldsWriter(mergedWriteState)) {
                mergedWriter.mergeOneField(fi, mergeState);
                mergedWriter.finish();
            }

            for (KnnVectorsReader reader : readers) {
                reader.close();
            }

            final List<String> files = Arrays.asList(directory.listAll());
            assertEquals(
                "Merged segment graph presence must match the merge threshold. Files: " + files,
                expectMergedGraph,
                hasFaissFileForSegment(files, "_merged")
            );

            final float[][] allVectors = new float[totalVectors][];
            for (int s = 0; s < numSegments; s++) {
                System.arraycopy(segmentVectors[s], 0, allVectors, s * vectorsPerSegment, vectorsPerSegment);
            }
            verifyVectorsReadable(mergeFormat, directory, mergedWriteState, fi, allVectors, totalVectors);
        }
    }

    /** Builds a MergeState over equally sized source segments, laid out back to back. */
    private static MergeState newMergeState(
        SegmentInfo mergedSegInfo,
        FieldInfos fieldInfos,
        KnnVectorsReader[] readers,
        int vectorsPerSegment
    ) {
        final int numSegments = readers.length;
        final MergeState.DocMap[] docMaps = new MergeState.DocMap[numSegments];
        final int[] maxDocs = new int[numSegments];
        final FieldInfos[] perSegFieldInfos = new FieldInfos[numSegments];
        for (int s = 0; s < numSegments; s++) {
            final int base = s * vectorsPerSegment;
            docMaps[s] = docID -> base + docID;
            maxDocs[s] = vectorsPerSegment;
            perSegFieldInfos[s] = fieldInfos;
        }
        return new MergeState(
            docMaps,
            mergedSegInfo,
            fieldInfos,
            null,
            null,
            null,
            null,
            perSegFieldInfos,
            new org.apache.lucene.util.Bits[numSegments],
            null,
            null,
            readers,
            maxDocs,
            InfoStream.NO_OUTPUT,
            Runnable::run,
            false,
            null
        );
    }

    /** Creates a mock FieldInfo for unit tests that don't need real Lucene I/O. */
    @SneakyThrows
    private FieldInfo mockFieldInfo(int fieldNumber) {
        FieldInfo fi = mock(FieldInfo.class);
        when(fi.getFieldNumber()).thenReturn(fieldNumber);
        when(fi.getVectorEncoding()).thenReturn(VectorEncoding.FLOAT32);
        when(fi.attributes()).thenReturn(Map.of(KNNConstants.VECTOR_DATA_TYPE_FIELD, "float"));
        when(fi.getName()).thenReturn("field" + fieldNumber);
        when(fi.getAttribute(KNNConstants.VECTOR_DATA_TYPE_FIELD)).thenReturn("float");

        java.lang.reflect.Field nameField = FieldInfo.class.getDeclaredField("name");
        nameField.setAccessible(true);
        nameField.set(fi, "field" + fieldNumber);

        return fi;
    }

    /** Creates a real FieldInfo with all required attributes for integration tests. */
    private FieldInfo createRealFieldInfo() {
        return createRealFieldInfo(1, VectorDataType.FLOAT, VectorSimilarityFunction.MAXIMUM_INNER_PRODUCT);
    }

    private FieldInfo createRealFieldInfo(int bits, VectorDataType dataType, VectorSimilarityFunction similarity) {
        final String spaceType = similarity == VectorSimilarityFunction.EUCLIDEAN ? "l2" : "innerproduct";
        return new FieldInfo(
            FIELD_NAME,
            0,
            false,
            false,
            false,
            IndexOptions.NONE,
            DocValuesType.NONE,
            DocValuesSkipIndexType.NONE,
            -1,
            Map.of(
                KNNConstants.PARAMETERS,
                String.format(Locale.ROOT, PARAMETERS_JSON_TEMPLATE, spaceType, dataType.getValue(), bits),
                KNNConstants.VECTOR_DATA_TYPE_FIELD,
                dataType.getValue(),
                KNNConstants.KNN_ENGINE,
                "faiss",
                KNNConstants.SQ_CONFIG,
                "bits=" + bits,
                KNNVectorFieldMapper.KNN_FIELD,
                "true"
            ),
            0,
            0,
            0,
            DIMENSION,
            VectorEncoding.FLOAT32,
            similarity,
            false,
            false
        );
    }

    /** Creates a SegmentInfo for integration tests. */
    private SegmentInfo createSegmentInfo(org.apache.lucene.store.Directory directory, String segName, int maxDoc) {
        return new SegmentInfo(
            directory,
            Version.LATEST,
            Version.LATEST,
            segName,
            maxDoc,
            false,
            false,
            null,
            Collections.emptyMap(),
            StringHelper.randomId(),
            Collections.emptyMap(),
            null
        );
    }

    /** Creates a SegmentWriteState for integration tests. */
    private SegmentWriteState createWriteState(org.apache.lucene.store.Directory directory, String segName, int maxDoc) {
        final FieldInfo fi = createRealFieldInfo();
        final FieldInfos fieldInfos = new FieldInfos(new FieldInfo[] { fi });
        final SegmentInfo segInfo = createSegmentInfo(directory, segName, maxDoc);
        return new SegmentWriteState(InfoStream.NO_OUTPUT, directory, segInfo, fieldInfos, null, IOContext.DEFAULT, FIELD_NAME);
    }

    /** Generates random float vectors with a fixed seed for reproducibility. */
    private float[][] generateRandomVectors(int numVectors, int dimension) {
        final java.util.Random rng = new java.util.Random(42);
        final float[][] vectors = new float[numVectors][dimension];
        for (int i = 0; i < numVectors; i++) {
            for (int j = 0; j < dimension; j++) {
                vectors[i][j] = rng.nextFloat() * 2 - 1;
            }
        }
        return vectors;
    }

    /** Opens a reader on the written segment and verifies all vectors match the originals. */
    @SneakyThrows
    private void verifyVectorsReadable(
        Faiss1040ScalarQuantizedKnnVectorsFormat format,
        org.apache.lucene.store.Directory directory,
        SegmentWriteState writeState,
        FieldInfo fi,
        float[][] expectedVectors,
        int expectedCount
    ) {
        final SegmentReadState readState = new SegmentReadState(
            directory,
            writeState.segmentInfo,
            new FieldInfos(new FieldInfo[] { fi }),
            IOContext.DEFAULT,
            FIELD_NAME
        );

        try (KnnVectorsReader knnReader = format.fieldsReader(readState)) {
            FloatVectorValues fvv = knnReader.getFloatVectorValues(FIELD_NAME);
            assertNotNull(fvv);
            assertEquals(expectedCount, fvv.size());
            assertEquals(DIMENSION, fvv.dimension());

            KnnVectorValues.DocIndexIterator it = fvv.iterator();
            int count = 0;
            while (it.nextDoc() != KnnVectorValues.DocIndexIterator.NO_MORE_DOCS) {
                assertArrayEquals(expectedVectors[count], fvv.vectorValue(it.index()), 0.0f);
                count++;
            }
            assertEquals(expectedCount, count);
        }
    }
}
