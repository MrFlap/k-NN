/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.codec.nativeindex.remote;

import lombok.SneakyThrows;
import org.apache.lucene.index.VectorSimilarityFunction;
import org.opensearch.common.xcontent.json.JsonXContent;
import org.opensearch.core.xcontent.DeprecationHandler;
import org.opensearch.core.xcontent.NamedXContentRegistry;
import org.opensearch.knn.KNNTestCase;
import org.opensearch.knn.index.VectorDataType;
import org.opensearch.knn.index.vectorvalues.KNNFloatVectorValues;
import org.opensearch.knn.index.vectorvalues.KNNVectorValues;
import org.opensearch.knn.index.vectorvalues.KNNVectorValuesFactory;
import org.opensearch.knn.index.vectorvalues.TestVectorValues;

import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Base64;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;

/**
 * Checks the 2-bit OSQ upload records against golden files written by Lucene 10.6.1 with the same quantizer settings
 * (data/remoteindexbuild/osq2), which the remote index builder decodes in its own tests.
 */
public class Osq2VectorEncoderTests extends KNNTestCase {

    public void testGoldenRecords() {
        for (String similarity : new String[] { "l2", "ip" }) {
            for (int dimension : new int[] { 768, 100 }) {
                final String name = similarity + "-d" + dimension;
                final List<float[]> vectors = readVectors(name + ".f32", dimension);
                final Osq2VectorEncoder encoder = new Osq2VectorEncoder(
                    "l2".equals(similarity) ? VectorSimilarityFunction.EUCLIDEAN : VectorSimilarityFunction.MAXIMUM_INNER_PRODUCT,
                    readVectors(name + ".centroid.f32", dimension).get(0)
                );
                final byte[] expected = readGolden(name + ".knnvec");
                assertEquals(name, expected.length, (long) vectors.size() * encoder.recordBytes());
                assertArrayEquals(name, expected, readStream(vectors, encoder));
                // The input vectors must not be modified (scalarQuantize centers in place)
                assertArrayEquals(readVectors(name + ".f32", dimension).get(0), vectors.get(0), 0f);
            }
        }
    }

    public void testRecordBytes() {
        assertEquals(208, new Osq2VectorEncoder(VectorSimilarityFunction.EUCLIDEAN, new float[768]).recordBytes());
        assertEquals(48, new Osq2VectorEncoder(VectorSimilarityFunction.EUCLIDEAN, new float[100]).recordBytes());
    }

    @SneakyThrows
    public void testMultiPartStreamsMatchSingleStream() {
        final List<float[]> vectors = readVectors("l2-d768.f32", 768);
        final Supplier<KNNFloatVectorValues> supplier = () -> floatValues(vectors);
        final Osq2VectorEncoder encoder = Osq2VectorEncoder.fromVectors(supplier.get(), VectorSimilarityFunction.EUCLIDEAN);
        final long blobLength = (long) vectors.size() * encoder.recordBytes();
        // Part sizes that are not a multiple of the record size, so parts start and end mid-record
        final long partSize = randomLongBetween(1, 2000);
        final ByteArrayOutputStream parts = new ByteArrayOutputStream();
        for (long position = 0; position < blobLength; position += partSize) {
            final long size = Math.min(partSize, blobLength - position);
            parts.write(new VectorValuesInputStream(supplier.get(), VectorDataType.FLOAT, position, size, encoder).readAllBytes());
        }
        final byte[] single = new VectorValuesInputStream(supplier.get(), VectorDataType.FLOAT, 0, Long.MAX_VALUE, encoder).readAllBytes();
        assertEquals(blobLength, single.length);
        assertArrayEquals(single, parts.toByteArray());
    }

    @SneakyThrows
    public void testFromVectorsUsesMean() {
        final List<float[]> vectors = List.of(new float[] { 1, 2, 3 }, new float[] { 3, 4, 5 }, new float[] { 5, 0, -2 });
        final Osq2VectorEncoder encoder = Osq2VectorEncoder.fromVectors(
            floatValues(vectors),
            VectorSimilarityFunction.MAXIMUM_INNER_PRODUCT
        );
        assertArrayEquals(new float[] { 3, 2, 2 }, decodeCentroid(encoder.toRequestField()), 0f);

        // Golden centroids were accumulated in float, ours in double: equal up to rounding
        final float[] golden = readVectors("ip-d768.centroid.f32", 768).get(0);
        final float[] ours = decodeCentroid(
            Osq2VectorEncoder.fromVectors(floatValues(readVectors("ip-d768.f32", 768)), VectorSimilarityFunction.MAXIMUM_INNER_PRODUCT)
                .toRequestField()
        );
        assertArrayEquals(golden, ours, 1e-6f);
    }

    @SneakyThrows
    public void testRequestField() {
        final float[] centroid = readVectors("l2-d768.centroid.f32", 768).get(0);
        final Map<String, Object> field = new Osq2VectorEncoder(VectorSimilarityFunction.EUCLIDEAN, centroid).toRequestField();
        assertEquals(5, field.size());
        assertEquals("osq", field.get("type"));
        assertEquals(2, field.get("bits"));
        assertEquals("lucene104_dibit", field.get("layout"));
        assertArrayEquals(readGolden("l2-d768.centroid.f32"), Base64.getDecoder().decode((String) field.get("centroid")));
        final Map<String, Object> meta = JsonXContent.jsonXContent.createParser(
            NamedXContentRegistry.EMPTY,
            DeprecationHandler.THROW_UNSUPPORTED_OPERATION,
            new String(readGolden("l2-d768.json"))
        ).map();
        assertEquals(((Number) meta.get("centroid_dp")).floatValue(), (float) field.get("centroid_dp"), 0f);
    }

    public void testSimilarity() {
        assertEquals(VectorSimilarityFunction.EUCLIDEAN, Osq2VectorEncoder.similarity("l2"));
        assertEquals(VectorSimilarityFunction.MAXIMUM_INNER_PRODUCT, Osq2VectorEncoder.similarity("innerproduct"));
        assertNull(Osq2VectorEncoder.similarity("cosinesimil"));
        assertNull(Osq2VectorEncoder.similarity("hamming"));
        assertNull(Osq2VectorEncoder.similarity(null));
    }

    @SneakyThrows
    private static byte[] readStream(List<float[]> vectors, Osq2VectorEncoder encoder) {
        return new VectorValuesInputStream(floatValues(vectors), VectorDataType.FLOAT, 0, Long.MAX_VALUE, encoder).readAllBytes();
    }

    private static KNNFloatVectorValues floatValues(List<float[]> vectors) {
        final KNNVectorValues<float[]> values = KNNVectorValuesFactory.getVectorValues(
            VectorDataType.FLOAT,
            new TestVectorValues.PreDefinedFloatVectorValues(vectors)
        );
        return (KNNFloatVectorValues) values;
    }

    private static float[] decodeCentroid(Map<String, Object> field) {
        final ByteBuffer bytes = ByteBuffer.wrap(Base64.getDecoder().decode((String) field.get("centroid"))).order(ByteOrder.LITTLE_ENDIAN);
        final float[] centroid = new float[bytes.remaining() / Float.BYTES];
        bytes.asFloatBuffer().get(centroid);
        return centroid;
    }

    private static List<float[]> readVectors(String file, int dimension) {
        final ByteBuffer bytes = ByteBuffer.wrap(readGolden(file)).order(ByteOrder.LITTLE_ENDIAN);
        final List<float[]> vectors = new ArrayList<>();
        while (bytes.hasRemaining()) {
            final float[] vector = new float[dimension];
            bytes.asFloatBuffer().get(vector);
            bytes.position(bytes.position() + dimension * Float.BYTES);
            vectors.add(vector);
        }
        return vectors;
    }

    @SneakyThrows
    private static byte[] readGolden(String file) {
        return Files.readAllBytes(
            Path.of(Osq2VectorEncoderTests.class.getClassLoader().getResource("data/remoteindexbuild/osq2/" + file).toURI())
        );
    }
}
