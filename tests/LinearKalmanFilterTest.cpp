#include <Eigen/Dense>
#include <limits>
#include <stdexcept>
#include <string>

#include "LinearKalmanFilter.hpp"
#include "ZeroAllocationTestFixture.hpp"
#include "gtest/gtest.h"

namespace {

template <typename ScalarType, int StateDimension>
using StateSpaceVector = Eigen::Matrix<ScalarType, StateDimension, 1>;

template <typename ScalarType, int StateDimension>
using StateSpaceMatrix = Eigen::Matrix<ScalarType, StateDimension, StateDimension>;

template <typename ScalarType, int StateDimension>
struct FilterParams {
    StateSpaceVector<ScalarType, StateDimension> stateVector =
        StateSpaceVector<ScalarType, StateDimension>::Zero();
    StateSpaceMatrix<ScalarType, StateDimension> transitionMatrix =
        StateSpaceMatrix<ScalarType, StateDimension>::Identity();
    StateSpaceMatrix<ScalarType, StateDimension> errorCovarianceMatrix =
        StateSpaceMatrix<ScalarType, StateDimension>::Identity();
    StateSpaceMatrix<ScalarType, StateDimension> processNoiseMatrix =
        StateSpaceMatrix<ScalarType, StateDimension>::Identity();
};

template <typename ScalarType, int StateDimension>
void EXPECT_FILTER_EQ(const LinearKalmanFilter<ScalarType, StateDimension>& filter,
                      const FilterParams<ScalarType, StateDimension>& params) {
    EXPECT_TRUE(params.stateVector.isApprox(filter.GetStateVector()));
    EXPECT_TRUE(params.transitionMatrix.isApprox(filter.GetTransitionMatrix()));
    EXPECT_TRUE(params.errorCovarianceMatrix.isApprox(filter.GetErrorCovarianceMatrix()));
    EXPECT_TRUE(params.processNoiseMatrix.isApprox(filter.GetProcessNoiseMatrix()));
}

template <typename ScalarType, int StateDimension>
LinearKalmanFilter<ScalarType, StateDimension> LinearKalmanFilterFromParams(
    FilterParams<ScalarType, StateDimension> params) {
    return LinearKalmanFilter<ScalarType, StateDimension>{
        params.stateVector, params.transitionMatrix, params.errorCovarianceMatrix,
        params.processNoiseMatrix};
};

class LinearKalmanFilterZeroAllocationTestFixture : public ZeroAllocationTestFixture {
    using ZeroAllocationTestFixture::SetUp;
    using ZeroAllocationTestFixture::TearDown;
};

TEST_F(LinearKalmanFilterZeroAllocationTestFixture, TemplatizedScalarTypes) {
    constexpr int StateDimension = 2;

    {
        using ScalarType = double;
        FilterParams<ScalarType, StateDimension> params;
        LinearKalmanFilter<ScalarType, StateDimension> uUt = LinearKalmanFilterFromParams(params);

        EXPECT_FILTER_EQ(uUt, params);
    }

    {
        using ScalarType = float;
        FilterParams<ScalarType, StateDimension> params;
        LinearKalmanFilter<ScalarType, StateDimension> uUt = LinearKalmanFilterFromParams(params);

        EXPECT_FILTER_EQ(uUt, params);
    }
}

TEST_F(LinearKalmanFilterZeroAllocationTestFixture, TemplatizedStateDimensions) {
    using ScalarType = double;

    {
        constexpr int StateDimension = 2;
        FilterParams<ScalarType, StateDimension> params;
        LinearKalmanFilter<ScalarType, StateDimension> uUt = LinearKalmanFilterFromParams(params);

        EXPECT_FILTER_EQ(uUt, params);
    }

    {
        constexpr int StateDimension = 3;
        FilterParams<ScalarType, StateDimension> params;
        LinearKalmanFilter<ScalarType, StateDimension> uUt = LinearKalmanFilterFromParams(params);

        EXPECT_FILTER_EQ(uUt, params);
    }
}

TEST_F(LinearKalmanFilterZeroAllocationTestFixture, PredictStep) {
    using ScalarType = double;
    constexpr int StateDimension = 2;

    FilterParams<ScalarType, StateDimension> params;
    params.stateVector << 1, 2;
    // clang-format off
    params.transitionMatrix << 1, 2, 
                               3, 4;
    params.errorCovarianceMatrix << 2, 1,
                                    1, 3;
    params.processNoiseMatrix << 0.5, 0.1,
                                 0.1, 0.25;
    // clang-format on
    LinearKalmanFilter<ScalarType, StateDimension> uUt = LinearKalmanFilterFromParams(params);

    uUt.Predict();

    StateSpaceVector<ScalarType, StateDimension> expectedStateVector;
    expectedStateVector << 5, 11;
    StateSpaceMatrix<ScalarType, StateDimension> expectedErrorCovarianceMatrix;
    // clang-format off
    expectedErrorCovarianceMatrix << 18.5, 40.1,
                                     40.1, 90.25;
    // clang-format on
    EXPECT_TRUE(uUt.GetStateVector().isApprox(expectedStateVector));
    EXPECT_TRUE(uUt.GetErrorCovarianceMatrix().isApprox(expectedErrorCovarianceMatrix));
}

TEST_F(LinearKalmanFilterZeroAllocationTestFixture, UpdateStep) {
    using ScalarType = double;
    constexpr int StateDimension = 3;
    constexpr int SensorDimension = 2;

    FilterParams<ScalarType, StateDimension> filterParams;
    Eigen::Matrix<ScalarType, SensorDimension, 1> testSensorReading;
    Eigen::Matrix<ScalarType, SensorDimension, SensorDimension> testSensorErrorCovariance;
    Eigen::Matrix<ScalarType, SensorDimension, StateDimension> testMeasurementMatrix;
    StateSpaceVector<ScalarType, StateDimension> expectedStateVector;
    StateSpaceMatrix<ScalarType, StateDimension> expectedErrorCovarianceMatrix;

    // clang-format off
    filterParams.stateVector << 2.0, 4.0, 1.0;

    testSensorReading << 4.0, 9.0;

    testSensorErrorCovariance << 1.0, 0.0,
                                 0.0, 1.0;

    testMeasurementMatrix << 1.0, 0.0, 0.0,
                             0.0, 1.0, 1.0;

    expectedStateVector << 3.0, 16.0 / 3.0, 7.0 / 3.0;

    expectedErrorCovarianceMatrix << 0.5,        0.0,        0.0,
                                     0.0,  2.0 / 3.0, -1.0 / 3.0,
                                     0.0, -1.0 / 3.0,  2.0 / 3.0;
    // clang-format on

    LinearKalmanFilter<ScalarType, StateDimension> uUt = LinearKalmanFilterFromParams(filterParams);
    uUt.Update<SensorDimension>(testSensorReading, testSensorErrorCovariance,
                                testMeasurementMatrix);

    EXPECT_TRUE(uUt.GetStateVector().isApprox(expectedStateVector));
    EXPECT_TRUE(uUt.GetErrorCovarianceMatrix().isApprox(expectedErrorCovarianceMatrix));
}

TEST(KalmanFilterInitTests, InitWithAsymmetricErrorCovarianceIsError) {
    FilterParams<double, 2> params;
    params.errorCovarianceMatrix(1, 0)++;

    EXPECT_THROW(
        {
            try {
                LinearKalmanFilterFromParams(params);
            } catch (const std::invalid_argument& e) {
                EXPECT_STREQ(e.what(), KalmanFilterErrors::AsymmetricErrorCovariance);
                throw;
            }
        },
        std::invalid_argument);
}

TEST(KalmanFilterInitTests, InitWithAsymmetricProcessNoiseIsError) {
    FilterParams<double, 2> params;
    params.processNoiseMatrix(1, 0)++;

    EXPECT_THROW(
        {
            try {
                LinearKalmanFilterFromParams(params);
            } catch (const std::invalid_argument& e) {
                EXPECT_STREQ(e.what(), KalmanFilterErrors::AsymmetricProcessNoise);
                throw;
            }
        },
        std::invalid_argument);
}

TEST(KalmanFilterInitTests, InitWithInvalidNumericInputsIsError) {
    const double invalidValues[] = {std::numeric_limits<double>::quiet_NaN(),
                                    std::numeric_limits<double>::infinity()};

    for (double badVal : invalidValues) {
        {
            FilterParams<double, 2> params;
            params.stateVector(0) = badVal;

            EXPECT_THROW(
                {
                    try {
                        LinearKalmanFilterFromParams(params);
                    } catch (const std::invalid_argument& e) {
                        EXPECT_STREQ(e.what(), KalmanFilterErrors::NonFiniteStateVector);
                        throw;
                    }
                },
                std::invalid_argument);
        }

        {
            FilterParams<double, 2> params;
            params.transitionMatrix(0, 0) = badVal;

            EXPECT_THROW(
                {
                    try {
                        LinearKalmanFilterFromParams(params);
                    } catch (const std::invalid_argument& e) {
                        EXPECT_STREQ(e.what(), KalmanFilterErrors::NonFiniteTransitionMatrix);
                        throw;
                    }
                },
                std::invalid_argument);
        }

        {
            FilterParams<double, 2> params;
            params.errorCovarianceMatrix(0, 0) = badVal;

            EXPECT_THROW(
                {
                    try {
                        LinearKalmanFilterFromParams(params);
                    } catch (const std::invalid_argument& e) {
                        EXPECT_STREQ(e.what(), KalmanFilterErrors::NonFiniteErrorCovarianceMatrix);
                        throw;
                    }
                },
                std::invalid_argument);
        }

        {
            FilterParams<double, 2> params;
            params.processNoiseMatrix(0, 0) = badVal;

            EXPECT_THROW(
                {
                    try {
                        LinearKalmanFilterFromParams(params);
                    } catch (const std::invalid_argument& e) {
                        EXPECT_STREQ(e.what(), KalmanFilterErrors::NonFiniteProcessNoiseMatrix);
                        throw;
                    }
                },
                std::invalid_argument);
        }
    }
}

TEST(KalmanFilterInitTests, InitWithNonPositiveSemiDefiniteErrorCovarianceMatrixIsError) {
    {
        FilterParams<double, 2> params;
        params.errorCovarianceMatrix(1, 1) *= -1;

        EXPECT_THROW(
            {
                try {
                    LinearKalmanFilterFromParams(params);
                } catch (const std::invalid_argument& e) {
                    EXPECT_STREQ(e.what(),
                                 KalmanFilterErrors::NonPositiveSemiDefiniteErrorCovariance);
                    throw;
                }
            },
            std::invalid_argument);
    }

    {
        FilterParams<double, 2> params;
        params.errorCovarianceMatrix << 1.0, 5.0, 5.0, 1.0;

        EXPECT_THROW(
            {
                try {
                    LinearKalmanFilterFromParams(params);
                } catch (const std::invalid_argument& e) {
                    EXPECT_STREQ(e.what(),
                                 KalmanFilterErrors::NonPositiveSemiDefiniteErrorCovariance);
                    throw;
                }
            },
            std::invalid_argument);
    }
}

TEST(KalmanFilterInitTests, InitWithNonPositiveSemiDefiniteProcessNoiseMatrixIsError) {
    {
        FilterParams<double, 2> params;
        params.processNoiseMatrix(1, 1) *= -1;

        EXPECT_THROW(
            {
                try {
                    LinearKalmanFilterFromParams(params);
                } catch (const std::invalid_argument& e) {
                    EXPECT_STREQ(e.what(), KalmanFilterErrors::NonPositiveSemiDefiniteProcessNoise);
                    throw;
                }
            },
            std::invalid_argument);
    }

    {
        FilterParams<double, 2> params;
        params.processNoiseMatrix << 1.0, 5.0, 5.0, 1.0;

        EXPECT_THROW(
            {
                try {
                    LinearKalmanFilterFromParams(params);
                } catch (const std::invalid_argument& e) {
                    EXPECT_STREQ(e.what(), KalmanFilterErrors::NonPositiveSemiDefiniteProcessNoise);
                    throw;
                }
            },
            std::invalid_argument);
    }
}

}  // namespace
