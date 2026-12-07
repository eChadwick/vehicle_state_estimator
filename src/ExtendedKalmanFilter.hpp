#pragma once

#include "KalmanFilterBase.hpp"

template <typename ScalarType, int StateDimension>
class ExtendedKalmanFilter
    : public KalmanFilterBase<ExtendedKalmanFilter<ScalarType, StateDimension>, ScalarType,
                              StateDimension> {
  public:
    using Base = KalmanFilterBase<ExtendedKalmanFilter<ScalarType, StateDimension>, ScalarType,
                                  StateDimension>;
    using typename Base::StateSpaceMatrix;
    using typename Base::StateSpaceVector;

    ExtendedKalmanFilter(const StateSpaceVector& stateVector,
                         const StateSpaceMatrix& errorCovarianceMatrix,
                         const StateSpaceMatrix& processNoiseMatrix)
        : Base(stateVector, errorCovarianceMatrix, processNoiseMatrix) {}
};