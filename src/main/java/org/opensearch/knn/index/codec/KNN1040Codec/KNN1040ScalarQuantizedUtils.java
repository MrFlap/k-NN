/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.codec.KNN1040Codec;

import lombok.experimental.UtilityClass;
import org.apache.lucene.codecs.hnsw.FlatVectorsReader;
import org.apache.lucene.codecs.lucene104.Lucene104ScalarQuantizedVectorsReader;
import org.apache.lucene.index.FieldInfo;
import org.apache.lucene.index.FloatVectorValues;
import org.apache.lucene.index.VectorSimilarityFunction;
import org.apache.lucene.util.quantization.OptimizedScalarQuantizer;
import org.apache.lucene.util.quantization.QuantizedByteVectorValues;
import org.apache.lucene.util.quantization.QuantizedByteVectorValues.ScalarEncoding;
import org.apache.lucene.index.KnnVectorValues;

import java.io.IOException;
import java.lang.reflect.Constructor;
import java.lang.reflect.Field;
import java.util.Locale;

/**
 * Utility class for extracting quantized vector values from Lucene's internal reader structures.
 *
 * <p>Lucene's {@code Lucene104ScalarQuantizedVectorsReader} returns a {@code ScalarQuantizedVectorValues}
 * from {@code getFloatVectorValues()}, which wraps both raw float vectors and their quantized counterparts.
 * The quantized values are stored in a private {@code quantizedVectorValues} field. When only those float
 * values are at hand, {@link #extractQuantizedByteVectorValues} reaches that field by reflection; this is used by
 * the search path ({@link KNN1040ScalarQuantizedVectorScorer}). When the reader itself is at hand, as on the write
 * path ({@link Faiss1040ScalarQuantizedKnnVectorsWriter}), the public
 * {@link Lucene104ScalarQuantizedVectorsReader#getQuantizedVectorValues} is used.
 */
@UtilityClass
class KNN1040ScalarQuantizedUtils {
    private static final String QUANTIZED_VECTOR_VALUES_FIELD_NAME = "quantizedVectorValues";
    private static final String LUCENE104_PACKAGE = "org.apache.lucene.codecs.lucene104.";

    /**
     * Extracts {@link QuantizedByteVectorValues} from the given {@link KnnVectorValues} via reflection.
     *
     * <p>The {@code floatVectorValues} parameter is expected to be a {@code ScalarQuantizedVectorValues}
     * instance returned by {@code Lucene104ScalarQuantizedVectorsReader.getFloatVectorValues()}.
     * This wrapper holds a private {@code quantizedVectorValues} field containing the 1-bit binary
     * quantized codes and their correction factors (lower/upper intervals, additional correction,
     * and quantized component sum).
     *
     * @param floatVectorValues the vector values instance to extract quantized values from;
     *                          typically a {@code ScalarQuantizedVectorValues}
     * @return the extracted {@link QuantizedByteVectorValues}, or {@code null} if not found
     * and {@code throwExceptionIfNotFound} is {@code false}
     * @throws IOException if extraction fails and {@code throwExceptionIfNotFound} is {@code true}
     */

    public static QuantizedByteVectorValues extractQuantizedByteVectorValues(final KnnVectorValues floatVectorValues) throws IOException {
        try {
            final Field f = floatVectorValues.getClass().getDeclaredField(QUANTIZED_VECTOR_VALUES_FIELD_NAME);
            f.setAccessible(true);
            return (QuantizedByteVectorValues) f.get(floatVectorValues);
        } catch (NoSuchFieldException | IllegalAccessException e) {
            throw new IOException(
                String.format(
                    Locale.ROOT,
                    "Failed to extract QuantizedByteVectorValues from floatVectorValues [%s/%s]."
                        + " This may indicate an incompatible Lucene version.",
                    floatVectorValues.getClass().getSimpleName(),
                    floatVectorValues
                ),
                e
            );
        }
    }

    /**
     * Returns 1-bit codes to build the Faiss HNSW graph from, whatever bit width the field stores. A 1-bit field
     * returns its stored codes, read through Lucene's public reader API. A 2/4-bit field is
     * re-quantized to 1-bit on the fly from the raw floats with the field's stored centroid, using the same view
     * Lucene's own merge uses ({@code QuantizedFloatVectorValues}, package-private, so built reflectively). The
     * 1-bit codes are never written to disk: the native build copies them into memory it frees once the graph is
     * written.
     *
     * @param flatVectorsReader Lucene's SQ flat reader, a {@link Lucene104ScalarQuantizedVectorsReader}
     * @param fieldInfo         the field to read
     */
    static QuantizedByteVectorValues singleBitQuantizedValues(final FlatVectorsReader flatVectorsReader, final FieldInfo fieldInfo)
        throws IOException {
        final QuantizedByteVectorValues stored = ((Lucene104ScalarQuantizedVectorsReader) flatVectorsReader).getQuantizedVectorValues(
            fieldInfo.getName()
        );
        if (stored.getScalarEncoding() == ScalarEncoding.SINGLE_BIT_QUERY_NIBBLE) {
            return stored;
        }
        final FloatVectorValues floatVectorValues = flatVectorsReader.getFloatVectorValues(fieldInfo.getName());
        final VectorSimilarityFunction similarityFunction = fieldInfo.getVectorSimilarityFunction();
        try {
            // Like Lucene's merge: .vec keeps raw vectors, but COSINE quantizes the normalized ones.
            final FloatVectorValues quantizerInput = similarityFunction == VectorSimilarityFunction.COSINE
                ? (FloatVectorValues) newLucene104Instance(
                    "NormalizedFloatVectorValues",
                    new Class<?>[] { FloatVectorValues.class },
                    floatVectorValues
                )
                : floatVectorValues;
            return (QuantizedByteVectorValues) newLucene104Instance(
                "Lucene104ScalarQuantizedVectorsWriter$QuantizedFloatVectorValues",
                new Class<?>[] { FloatVectorValues.class, OptimizedScalarQuantizer.class, ScalarEncoding.class, float[].class },
                quantizerInput,
                new OptimizedScalarQuantizer(similarityFunction),
                ScalarEncoding.SINGLE_BIT_QUERY_NIBBLE,
                stored.getCentroid()
            );
        } catch (ReflectiveOperationException e) {
            throw new IOException("Failed to build 1-bit quantized vector values. This may indicate an incompatible Lucene version.", e);
        }
    }

    private static Object newLucene104Instance(final String className, final Class<?>[] parameterTypes, final Object... args)
        throws ReflectiveOperationException {
        final Constructor<?> constructor = Class.forName(LUCENE104_PACKAGE + className).getDeclaredConstructor(parameterTypes);
        constructor.setAccessible(true);
        return constructor.newInstance(args);
    }
}
