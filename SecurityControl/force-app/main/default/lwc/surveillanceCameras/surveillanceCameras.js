import { LightningElement, track } from 'lwc';
import getLatestAlerts from '@salesforce/apex/SecurityDashboardController.getLatestAlerts';
import getPatrolUsersWithLocation from '@salesforce/apex/PatrolLocationService.getPatrolUsersWithLocation';
import assignAlertToLeastBusyPatrol from '@salesforce/apex/SecurityDashboardController.assignAlertToLeastBusyPatrol';
import { ShowToastEvent } from 'lightning/platformShowToastEvent';

export default class SurveillanceCameras extends LightningElement {
   @track mapCenter;
    @track mapMarkers = [];
    @track selectedMarkerValue;
    @track patrolUsers = [];
    @track alertTracker = {};
    
   @track cameras = [
    { 
        id: 'cam1', 
        location: 'Rockfort Temple Entrance', 
        lat: 10.8271, 
        lng: 78.6970, 
        statusText: 'Normal', 
        hasThreat: false, 
        iconName: 'utility:check', 
        iconVariant: 'success', 
        listClass: 'location-item state-safe',
        cardClass: 'cam-card',
        statusClass: 'status-label status-safe'
    },
    { 
        id: 'cam2', 
        location: 'Central Bus Stand', 
        lat: 10.7933, 
        lng: 78.6811, 
        statusText: 'Normal', 
        hasThreat: false, 
        iconName: 'utility:check', 
        iconVariant: 'success', 
        listClass: 'location-item state-safe',
        cardClass: 'cam-card',
        statusClass: 'status-label status-safe'
    },
    { 
        id: 'cam3', 
        location: 'Chathiram Bus Stand', 
        lat: 10.8296, 
        lng: 78.6917, 
        statusText: 'Normal', 
        hasThreat: false, 
        iconName: 'utility:check', 
        iconVariant: 'success', 
        listClass: 'location-item state-safe',
        cardClass: 'cam-card',
        statusClass: 'status-label status-safe'
    },
    { 
        id: 'cam4', 
        location: 'Srirangam Temple - North Tower', 
        lat: 10.8647, 
        lng: 78.6902, 
        statusText: 'Normal', 
        hasThreat: false, 
        iconName: 'utility:check', 
        iconVariant: 'success', 
        listClass: 'location-item state-safe',
        cardClass: 'cam-card',
        statusClass: 'status-label status-safe'
    },
    { 
        id: 'cam5', 
        location: 'Anna Nagar Main Road', 
        lat: 10.8030, 
        lng: 78.6900, 
        statusText: 'Normal', 
        hasThreat: false, 
        iconName: 'utility:check', 
        iconVariant: 'success', 
        listClass: 'location-item state-safe',
        cardClass: 'cam-card',
        statusClass: 'status-label status-safe'
    }
];

    @track patrols = [
        { 
            id: 'patrol1', 
            name: 'Patrol Officer 1', 
            lat: 10.8252, 
            lng: 78.6905, 
            status: 'Active'
        },
        { 
            id: 'patrol2', 
            name: 'Patrol Officer 2', 
            lat: 10.8000, 
            lng: 78.6850, 
            status: 'Active'
        },
        { 
            id: 'patrol3', 
            name: 'Patrol Officer 3', 
            lat: 10.8300, 
            lng: 78.6950, 
            status: 'Active'
        }
    ];

    connectedCallback() {
        this.initMarkers();
        this.loadPatrols();
        setInterval(() => { 
            this.fetchAlerts(); 
            this.loadPatrols();
        }, 30000);
    }

    loadPatrols() {
        getPatrolUsersWithLocation()
            .then(result => {
                this.patrolUsers = result;
                this.updateAllMarkers();
            })
            .catch(error => {
                console.error('Error loading patrol locations:', error);
            });
    }

    updateAllMarkers() {
        let allMarkers = [];
        
        // Add camera markers
        allMarkers = allMarkers.concat(this.cameras.map(cam => ({
            location: { Latitude: cam.lat, Longitude: cam.lng },
            title: `📷 ${cam.location}`,
            description: `Camera - ${cam.statusText}`,
            value: cam.id,
            icon: 'standard:camera'
        })));
        
        // Add hardcoded patrol markers
        allMarkers = allMarkers.concat(this.patrols.map(patrol => ({
            location: { 
                Latitude: patrol.lat, 
                Longitude: patrol.lng 
            },
            title: `👮 ${patrol.name}`,
            description: `Patrol - ${patrol.status}`,
            value: patrol.id,
            icon: 'standard:user'
        })));
        
        // Add dynamic patrol markers (from database)
        allMarkers = allMarkers.concat(this.patrolUsers.map((patrol, index) => ({
            location: { 
                Latitude: patrol.latitude || 10.8252, 
                Longitude: patrol.longitude || 78.6905 
            },
            title: `👮 ${patrol.name}`,
            description: `Patrol - Active`,
            value: `patrol_${patrol.id}`,
            icon: 'standard:user'
        })));
        
        this.mapMarkers = allMarkers;
    }

    handleLocationClick(event) {
        const camId = event.currentTarget.dataset.id;
        const selected = this.cameras.find(c => c.id === camId);
        
        if (selected) {
            // 1. Force the marker to be selected (opens the popup)
            this.selectedMarkerValue = camId;

            // 2. Create a NEW object reference to force map re-centering
            this.mapCenter = {
                location: { 
                    Latitude: selected.lat, 
                    Longitude: selected.lng 
                }
            };
            
            console.log('Centering map on:', selected.location);
        }
    }

    handlePatrolClick(event) {
        const patrolId = event.currentTarget.dataset.id;
        const selected = this.patrols.find(p => p.id === patrolId);
        
        if (selected) {
            // 1. Force the marker to be selected (opens the popup)
            this.selectedMarkerValue = patrolId;

            // 2. Create a NEW object reference to force map re-centering
            this.mapCenter = {
                location: { 
                    Latitude: selected.lat, 
                    Longitude: selected.lng 
                }
            };
            
            console.log('Centering map on patrol:', selected.name);
        }
    }

    fetchAlerts() {
        getLatestAlerts().then(result => { this.processAlerts(result); });
    }

    processAlerts(alerts) {
        alerts.forEach(alert => {
            const previousStatus = this.alertTracker[alert.Id];
            
            if (!previousStatus) {
                // NEW ALERT - Auto-assign to least busy patrol if not already assigned
                this.alertTracker[alert.Id] = alert.Status__c;
                
                if (!alert.Assigned_To__c && alert.Status__c === 'Pending') {
                    assignAlertToLeastBusyPatrol({ alertId: alert.Id })
                        .then(patrolId => {
                            this.showToast(
                                'Alert Auto-Assigned',
                                `Alert automatically assigned to the least busy patrol.`,
                                'success',
                                'pester'
                            );
                            this.updateAllMarkers();
                        })
                        .catch(error => {
                            console.error('Error auto-assigning alert:', error);
                        });
                }
            }
        });
    }

    showToast(title, message, variant, mode = 'dismissable') {
        this.dispatchEvent(
            new ShowToastEvent({
                title,
                message,
                variant,
                mode
            })
        );
    }

    initMarkers() {
        if (this.mapMarkers.length === 0) {
            this.updateAllMarkers();
        }
        
        // Initialize default center
        if (this.cameras.length > 0 && !this.mapCenter) {
            this.selectedMarkerValue = this.cameras[0].id;
            this.mapCenter = {
                location: { Latitude: this.cameras[0].lat, Longitude: this.cameras[0].lng }
            };
        }
    }
}