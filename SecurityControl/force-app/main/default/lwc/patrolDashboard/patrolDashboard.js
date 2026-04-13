import { LightningElement, api, track } from 'lwc';
import currentUserId from '@salesforce/user/Id';
import getMyAlerts from '@salesforce/apex/SecurityDashboardController.getMyAlerts';
import assignAndAcknowledge from '@salesforce/apex/SecurityDashboardController.assignAndAcknowledge';
import updatePatrolLocation from '@salesforce/apex/PatrolLocationService.updatePatrolLocation';
import { ShowToastEvent } from 'lightning/platformShowToastEvent';

export default class PatrolDashboard extends LightningElement {
    @api appVariant;
    @track alerts = [];
    @track error;
    timer;

    connectedCallback() {
        this.refreshAlerts();
        this.timer = window.setInterval(() => { this.refreshAlerts(); }, 30000);
    }

    disconnectedCallback() {
        if (this.timer) {
            clearInterval(this.timer);
            this.timer = null;
        }
    }

    refreshAlerts() {
        getMyAlerts()
            .then(result => {
                this.alerts = result.map(alert => ({
                    ...alert,
                    createdDateDisplay: alert.CreatedDate ? new Date(alert.CreatedDate).toLocaleString() : 'N/A',
                    videoUrl: alert.Video_ID__c ? `/sfc/servlet.shepherd/version/download/${alert.Video_ID__c}` : null,
                    statusClass: this.getStatusClass(alert.Status__c),
                    needsAck: alert.Status__c !== 'Acknowledged'
                }));
                this.error = undefined;
            })
            .catch(error => {
                this.error = error;
                this.alerts = [];
            });
    }

    handleAcknowledge(event) {
        const alertId = event.currentTarget?.dataset?.id || event.target?.dataset?.id;
        if (!alertId) {
            this.showToast('Error', 'Cannot find the alert to acknowledge.', 'error');
            return;
        }
        
        // Get current location
        if (navigator.geolocation) {
            navigator.geolocation.getCurrentPosition(
                (position) => {
                    const latitude = position.coords.latitude;
                    const longitude = position.coords.longitude;
                    
                    // Update patrol location and acknowledge
                    updatePatrolLocation({ userId: currentUserId, latitude, longitude })
                        .then(() => {
                            assignAndAcknowledge({ alertId, userId: currentUserId })
                                .then(() => {
                                    this.showToast(
                                        'Acknowledged',
                                        'Alert acknowledged and your location updated.',
                                        'success'
                                    );
                                    this.refreshAlerts();
                                })
                                .catch(error => {
                                    this.showToast('Error', 'Unable to acknowledge the alert.', 'error');
                                    console.error(error);
                                });
                        })
                        .catch(error => {
                            console.error('Error updating location:', error);
                            // Continue with acknowledgement even if location update fails
                            assignAndAcknowledge({ alertId, userId: currentUserId })
                                .then(() => {
                                    this.showToast('Acknowledged', 'Alert acknowledged.', 'success');
                                    this.refreshAlerts();
                                })
                                .catch(error => {
                                    this.showToast('Error', 'Unable to acknowledge the alert.', 'error');
                                    console.error(error);
                                });
                        });
                },
                (error) => {
                    // Location not available, proceed with acknowledgement
                    console.warn('Geolocation not available:', error);
                    assignAndAcknowledge({ alertId, userId: currentUserId })
                        .then(() => {
                            this.showToast('Acknowledged', 'Alert acknowledged.', 'success');
                            this.refreshAlerts();
                        })
                        .catch(error => {
                            this.showToast('Error', 'Unable to acknowledge the alert.', 'error');
                            console.error(error);
                        });
                }
            );
        } else {
            // Fallback: acknowledge without location
            assignAndAcknowledge({ alertId, userId: currentUserId })
                .then(() => {
                    this.showToast('Acknowledged', 'Alert acknowledged.', 'success');
                    this.refreshAlerts();
                })
                .catch(error => {
                    this.showToast('Error', 'Unable to acknowledge the alert.', 'error');
                    console.error(error);
                });
        }
    }

    get hasAlerts() {
        return this.alerts && this.alerts.length > 0;
    }

    getStatusClass(status) {
        switch (status) {
            case 'Escalated':
                return 'status-escalated';
            case 'Acknowledged':
                return 'status-acknowledged';
            case 'Investigating':
                return 'status-investigating';
            default:
                return 'status-pending';
        }
    }

    showToast(title, message, variant, mode = 'dismissable') {
        this.dispatchEvent(new ShowToastEvent({ title, message, variant, mode }));
    }
}